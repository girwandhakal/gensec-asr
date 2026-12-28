"""
What this file is for:
Stage 2. Runs the child-speech Whisper model over every clip, storing a greedy
ASR baseline and distinct sampled alternatives for correction.

High-level role in the pipeline:
This is where the raw material for correction comes from, and it sets the
information available downstream; the corrector can also generate words
absent from these candidates.

The first decode is deterministic greedy search. A separate, larger sampling
pool supplies alternatives. The deterministic transcript is always first in
the n-best input, and `1best_text` is never taken from the sampling pool.

This is the long stage. It saves as it goes and skips clips it has already
done, so a job that runs out of walltime just needs resubmitting.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import clip_seconds, load_config
from text import clean_whisper_text, normalize_prediction_for_scoring


def load_model(model_id: str, revision: str | None = None):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa" if device == "cuda" else "eager",
    ).to(device)
    # Legacy forced_decoder_ids from this checkpoint's generation_config
    # conflicts with the explicit task="transcribe" passed at call time;
    # transformers already prefers the explicit arg, this just silences the
    # per-batch warning about it.
    model.generation_config.forced_decoder_ids = None
    model.eval()

    print(f"Model:  {model_id}")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
    return processor, model, device, dtype


def unique_hypotheses(greedy_text: str, sampled_texts: list[str], limit: int) -> list[dict]:
    """Keep greedy first, then distinct alternatives in decoder output order."""
    greedy = clean_whisper_text(greedy_text)
    greedy_key = normalize_prediction_for_scoring(greedy)
    counts: Counter[str] = Counter()
    representatives: dict[str, str] = {}
    for text in sampled_texts:
        cleaned = clean_whisper_text(text)
        key = normalize_prediction_for_scoring(cleaned)
        if not key:
            continue
        counts[key] += 1
        representatives.setdefault(key, cleaned)

    chosen: list[tuple[str, str]] = [(greedy_key, greedy)] if greedy_key else []
    chosen.extend((key, text) for key, text in representatives.items() if key != greedy_key)

    return [
        {
            "rank": rank,
            "text": text,
            "score": None,
            "source": "greedy" if rank == 1 and key == greedy_key and greedy_key else "sampled",
            "sample_count": counts[key],
        }
        for rank, (key, text) in enumerate(chosen[:limit], start=1)
    ]


def decode_budget(audio_arrays, config) -> int:
    """How many tokens the longest clip in this batch could plausibly need.

    Whisper pads every clip to 30 seconds and will happily decode toward its
    448-token limit on a 2-second one. Sampling hid this because each draw
    stopped at its own EOS; beam search does not, and uncapped it made stage 2
    roughly 45x slower than it needs to be.
    """
    longest = max((len(audio) / config["sample_rate"] for audio in audio_arrays), default=0.0)
    budget = int(longest * config["asr_tokens_per_second"]) + config["asr_token_margin"]
    return max(config["asr_token_margin"], budget)


def transcribe_batch(
    audio_arrays, processor, model, device, dtype, config, utterance_ids: list[str] | None = None
) -> list[dict]:
    import torch

    inputs = processor(
        audio_arrays,
        sampling_rate=config["sample_rate"],
        return_tensors="pt",
    )
    input_features = inputs.input_features.to(device=device, dtype=dtype)

    budget = decode_budget(audio_arrays, config)
    with torch.inference_mode():
        greedy_sequences = model.generate(
            input_features,
            language="english",
            task="transcribe",
            do_sample=False,
            num_beams=1,
            num_return_sequences=1,
            max_new_tokens=budget,
        )
        if utterance_ids is not None:
            batch_seed = int.from_bytes(
                hashlib.sha256(
                    f"{config['seed']}:{'|'.join(utterance_ids)}".encode("utf-8")
                ).digest()[:4],
                "big",
            )
            torch.manual_seed(batch_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(batch_seed)
        sampled_sequences = model.generate(
            input_features,
            language="english",
            task="transcribe",
            do_sample=True,
            num_beams=1,
            num_return_sequences=config["asr_sample_pool_size"],
            temperature=config["temperature"],
            top_p=config["top_p"],
            top_k=config["top_k"],
            max_new_tokens=budget,
        )

    greedy_texts = processor.batch_decode(greedy_sequences, skip_special_tokens=True)
    sampled_texts = processor.batch_decode(sampled_sequences, skip_special_tokens=True)
    per_clip = config["asr_sample_pool_size"]
    if len(greedy_texts) != len(audio_arrays) or len(sampled_texts) != len(audio_arrays) * per_clip:
        raise RuntimeError("Whisper returned an unexpected number of transcripts")
    return [
        {
            "1best_text": clean_whisper_text(greedy_texts[i]),
            # Preserve the complete decoded pool before cleaning or deduplication.
            "sampled_texts": sampled_texts[i * per_clip:(i + 1) * per_clip],
            "nbest": unique_hypotheses(
                greedy_texts[i], sampled_texts[i * per_clip:(i + 1) * per_clip],
                config["num_return_sequences"],
            ),
        }
        for i in range(len(audio_arrays))
    ]


# The settings that determine what a cached n-best entry actually contains.
# Resuming keys on whether a clip id is already present, so without this a
# decoding change reruns nothing and the corpus stays whatever the previous
# strategy produced - the whole corpus silently disagreeing with the config
# archived next to the results.
DECODE_SIGNATURE_KEYS = (
    "asr_model_id",
    "seed",
    "asr_sample_pool_size",
    "temperature",
    "top_p",
    "top_k",
    "num_return_sequences",
    "asr_tokens_per_second",
    "asr_token_margin",
    "asr_batch_size",
    "sample_rate",
)


def decode_signature(config: dict, *, raw_samples: bool = False) -> str:
    payload = {key: config[key] for key in DECODE_SIGNATURE_KEYS if key in config}
    payload["decode_method"] = "greedy_plus_sampled_v2"
    if "pasketti_revision" in config:
        payload.update(
            decode_method="pasketti_vllm_per_utterance_seed_v1",
            revision=config["pasketti_revision"],
            max_tokens=config["pasketti_max_tokens"],
        )
    if not raw_samples:
        payload["candidate_selection"] = "first_distinct"
    return json.dumps(payload, sort_keys=True, default=str)


def pasketti_config(config: dict) -> dict:
    from hashlib import sha256

    settings = config["pasketti"]
    config = dict(
        config,
        asr_model_id=settings["model_id"],
        pasketti_revision=settings["revision"],
        pasketti_max_tokens=settings["max_tokens"],
        keep_empty_hypotheses=True,
        asr_batch_size=settings["batch_size"],
        asr_display_name="Pasketti Word",
    )
    for key in ("data_dir", "work_dir", "results_dir", "figure_dir"):
        config[key] /= "pasketti-word"
    data = config["data_dir"]
    # Keep old decode caches available when sampling settings change.
    stamp = sha256(decode_signature(config).encode()).hexdigest()[:16]
    decode_dir = data / "decode" / stamp
    config.update(
        nbest_path=decode_dir / "nbest.json",
        whisper_samples_path=decode_dir / "samples.json",
        processed_path=data / "processed_gensec.json",
        dropped_path=data / "dropped_gensec.json",
        splits_dir=data / "splits",
        predictions_dir=data / "predictions",
    )
    return config


def check_decode_signature(config: dict, output_path: Path, cached: int) -> None:
    """Refuse to extend a corpus that was decoded with different settings.

    Deliberately fatal rather than self-healing: regenerating means days of GPU
    time and discarding work nobody asked to discard, so that call belongs to
    whoever is running the job. Continuing would be worse than either option -
    it would mix two decoding strategies into one corpus and label the result
    with whichever config happened to be on disk when it finished.
    """
    stamp_path = output_path.with_suffix(".signature.json")
    current = decode_signature(config, raw_samples=output_path == config["whisper_samples_path"])

    if not stamp_path.is_file():
        if cached:
            raise SystemExit(
                f"{output_path.name} has {cached:,} cached clips but no decode signature; "
                "its baseline cannot be verified. Move it aside before regenerating."
            )
        stamp_path.write_text(current, encoding="utf-8")
        return

    previous = stamp_path.read_text(encoding="utf-8")
    if previous != current:
        # Duration bounds select eligible clips but do not change the decoded
        # text of an eligible clip. Older caches included those bounds in the
        # signature; retain their expensive ASR work and prune IDs below.
        try:
            old_payload = json.loads(previous)
            new_payload = json.loads(current)
        except json.JSONDecodeError:
            old_payload, new_payload = None, None
        if isinstance(old_payload, dict):
            for key in ("min_clip_seconds", "max_clip_seconds"):
                old_payload.pop(key, None)
            # shortcut: legacy caches assume the recorded batch size 4; regenerate if an override was used.
            if new_payload.get("asr_batch_size") == 4:
                old_payload.setdefault("asr_batch_size", 4)
        if old_payload == new_payload:
            stamp_path.write_text(current, encoding="utf-8")
            print(f"Updated compatible legacy decode signature: {output_path.name}")
            return
        raise SystemExit(
            f"Decode settings changed since {output_path.name} was generated.\n"
            f"  cached ({cached:,} clips): {previous}\n"
            f"  current:                   {current}\n"
            "Resuming keys on clip id, so those clips would keep their old decoding "
            "and the corpus would mix two strategies. Either revert the change in "
            f"configs/baseline.yaml, or move {output_path.name} and its .signature.json "
            "aside (see data/archive/) to regenerate the corpus from scratch."
        )


def generate_nbest(config: dict) -> None:
    pasketti = "pasketti_revision" in config
    keep_empty = pasketti or config.get("keep_empty_hypotheses", False)
    output_path = config["nbest_path"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    samples_path = config["whisper_samples_path"]
    samples_path.parent.mkdir(parents=True, exist_ok=True)
    samples: dict[str, dict] = {}
    if samples_path.is_file():
        samples = json.loads(samples_path.read_text(encoding="utf-8"))

    results: dict[str, dict] = {}
    if output_path.is_file():
        results = json.loads(output_path.read_text(encoding="utf-8"))
        print(f"Resuming from {len(results):,} clips already transcribed")

        # Requeue entries carrying no usable candidate at all. Note this catches
        # only empty ones: min_hypotheses is 1, so a clip that collapsed to a
        # single distinct string passes here and keeps its cached result. That
        # collapse is a decoding problem, and a decoding change is what
        # check_decode_signature() handles - this is not the check that
        # rescues those 49,088 single-candidate clips.
        stale = [uid for uid, entry in results.items()
                 if not keep_empty and len(entry.get("nbest", [])) < config["min_hypotheses"]]
        for uid in stale:
            del results[uid]
        if stale:
            print(f"Discarding {len(stale):,} stale/collapsed entries for regeneration")

    check_decode_signature(config, output_path, len(results))
    check_decode_signature(config, samples_path, len(samples))

    def save() -> None:
        # Save telemetry first so a persisted n-best entry has its raw samples.
        for path, records in ((samples_path, samples), (output_path, results)):
            temporary = path.with_suffix(".tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(records, handle, ensure_ascii=False, indent=2)
            temporary.replace(path)

    metadata = json.loads(config["metadata_path"].read_text(encoding="utf-8"))
    references = json.loads(config["reference_map_path"].read_text(encoding="utf-8"))
    if metadata.keys() != references.keys():
        raise ValueError("Reference and audio metadata ID sets differ; rerun stage 1")
    # Only the finalized paired rows can schedule Whisper. Never scan the folder.
    selected = config.get("decode_ids", metadata)
    clips = sorted(config["media_dir"] / metadata[uid]["audio_path"] for uid in selected)
    eligible = {p.stem for p in clips}
    audio_stamps = {}
    if pasketti:
        for path in clips:
            stat = path.stat()
            uid = path.stem
            stamp = [metadata[uid]["audio_path"], stat.st_size, stat.st_mtime_ns]
            audio_stamps[uid] = stamp
            if samples.get(uid, {}).get("audio") != stamp:
                samples.pop(uid, None)
                results.pop(uid, None)
    removed = len(results.keys() - eligible)
    if not pasketti:
        results = {uid: entry for uid, entry in results.items() if uid in eligible}
        samples = {uid: entry for uid, entry in samples.items() if uid in eligible}
    missing_samples = len(results.keys() - samples.keys())
    if missing_samples:
        print(f"Raw samples unavailable for {missing_samples:,} cached clips; "
              "only future decoding can record the original sampling pool")
    if removed and not pasketti:
        print(f"Ignoring {removed:,} cached clips outside finalized audio/reference pairs")
    for clip in clips:
        uid = clip.stem
        if uid in results or uid not in samples:
            continue
        sample = samples[uid]
        hypotheses = unique_hypotheses(
            sample["greedy_text"], sample["sampled_texts"], config["num_return_sequences"]
        )
        if keep_empty or len(hypotheses) >= config["min_hypotheses"]:
            results[uid] = {"1best_text": sample["greedy_text"], "nbest": hypotheses}

    # Longest-clip-wins is how the decode budget is set, so group similar
    # durations together; otherwise one 25 s clip lifts the budget for the
    # 0.1 s clips sharing its batch.
    todo = sorted((p for p in clips if p.stem not in results),
                  key=lambda p: clip_seconds(p.stem) or 0.0)
    print(f"Clips found: {len(clips):,} | to transcribe: {len(todo):,}")

    if not todo:
        save()
        return

    import librosa
    import torch

    if pasketti:
        from pasketti import load_decoder

        decode = load_decoder(config)
    else:
        processor, model, device, dtype = load_model(
            config["asr_model_id"], config.get("asr_model_revision")
        )
        torch.manual_seed(config["seed"])

        def decode(audio, ids):
            return transcribe_batch(audio, processor, model, device, dtype, config, ids)

    started = time.perf_counter()
    done = 0
    skipped_duration = 0
    failed = 0
    batch_ids: list[str] = []
    batch_audio: list = []

    def flush() -> None:
        nonlocal done, failed, batch_ids, batch_audio
        if not batch_audio:
            return

        def record(utterance_id: str, entry: dict) -> None:
            nonlocal done
            samples[utterance_id] = {
                "greedy_text": entry["1best_text"],
                "sampled_texts": entry.pop("sampled_texts"),
            }
            if pasketti:
                samples[utterance_id]["audio"] = audio_stamps[utterance_id]
            results[utterance_id] = entry
            done += 1

        failure = None
        try:
            for utterance_id, entry in zip(
                batch_ids, decode(batch_audio, batch_ids), strict=True
            ):
                record(utterance_id, entry)
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"

        # The retry has to happen out here, not in the except block. While that
        # block is running the traceback still references the failed call's
        # frames - every activation and cache it allocated - so on an OOM there
        # is no memory to retry into and all the singles fail too. Leaving the
        # block drops those references; empty_cache then returns the blocks.
        if failure is not None:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[batch failed, retrying singly] {failure}")

            for utterance_id, audio in zip(batch_ids, batch_audio):
                try:
                    record(
                        utterance_id,
                        decode([audio], [utterance_id])[0],
                    )
                except Exception as inner:
                    failed += 1
                    print(f"[skip] {utterance_id}: {type(inner).__name__}: {inner}")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        batch_ids, batch_audio = [], []

    for clip in todo:
        try:
            audio, _ = librosa.load(clip, sr=config["sample_rate"], mono=True)
        except Exception as error:
            failed += 1
            print(f"[skip] {clip.name}: {type(error).__name__}: {error}")
            continue

        # A handful of clips are whole sessions or empty. Whisper only sees the
        # first 30 seconds, so transcribing them would score against a
        # transcript it never had a chance to produce.
        seconds = len(audio) / config["sample_rate"]
        if not config["min_clip_seconds"] <= seconds <= config["max_clip_seconds"]:
            skipped_duration += 1
            continue

        batch_ids.append(clip.stem)
        batch_audio.append(audio)

        if len(batch_audio) >= config["asr_batch_size"]:
            flush()
            if done and done % config["asr_save_every"] < config["asr_batch_size"]:
                save()
                rate = done / (time.perf_counter() - started)
                print(f"[{done:,}/{len(todo):,}] {rate:.2f} clips/sec")

    flush()
    save()
    if pasketti and eligible - results.keys():
        raise RuntimeError(f"Pasketti hypotheses missing for {len(eligible - results.keys()):,} clips")
    if failed and config.get("require_decode_success"):
        raise RuntimeError(f"Whisper decoding failed for {failed:,} clips")

    elapsed = time.perf_counter() - started
    print(f"Transcribed:        {done:,}")
    print(f"Skipped (duration): {skipped_duration:,}")
    print(f"Failed:             {failed:,}")
    print(f"Time:               {elapsed / 60:.1f} min")
    print(f"Wrote {output_path}")
    print(f"Wrote {samples_path}")


def main(config: dict | None = None) -> None:
    generate_nbest(config or load_config())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pasketti-manifest", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.pasketti_manifest:
        config = pasketti_config(config)
        with args.pasketti_manifest.open(encoding="utf-8", newline="") as handle:
            config["decode_ids"] = [row["id"] for row in csv.DictReader(handle)]
    main(config)
