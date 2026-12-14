"""Run configuration, frozen partitions and report pairing for the ASR comparison."""

import csv
import hashlib
import json

import pandas as pd

from audio_filter import audio_filter
from child_splits import ChildSplits, make_splits
from config import GENSEC_SYSTEM, baseline_system, clip_seconds, predictions_path
from reference_io import read_prediction_rows

PARTITIONS = ("train", "validation", "test")


def freeze_partitions(config, path):
    references = json.loads(config["reference_map_path"].read_text(encoding="utf-8"))
    metadata = json.loads(config["metadata_path"].read_text(encoding="utf-8"))
    paths = [config["splits_dir"] / f"{name}_split.csv" for name in PARTITIONS]
    eligible = {
        uid: reference for uid, reference in references.items()
        if reference.strip() and not audio_filter(uid, reference, config)
        and clip_seconds(uid) <= config["max_clip_seconds"]
    }
    if all(part.is_file() for part in paths):
        partitions = ChildSplits(*(pd.read_csv(
            part, usecols=["id", "output"], dtype=str, keep_default_na=False,
        ) for part in paths))
    else:
        examples = pd.DataFrame(eligible.items(), columns=["id", "output"])
        partitions = make_splits(examples, config, metadata)

    rows = []
    ids = set()
    assigned = {}
    transcripts = {}
    for name, frame in zip(PARTITIONS, partitions, strict=True):
        for uid, truth in frame[["id", "output"]].itertuples(index=False, name=None):
            if uid in ids or eligible.get(uid) != truth:
                raise ValueError(f"Invalid or stale Whisper split entry {uid}; refresh Whisper inputs")
            child = metadata[uid]["child_id"]
            transcript = uid.split("_", 1)[0]
            if (assigned.setdefault(child, name) != name
                    or transcripts.setdefault(transcript, name) != name):
                raise ValueError(f"Identity crosses comparison partitions at {uid}")
            ids.add(uid)
            rows.append({"id": uid, "split": name, "child_id": child, "reference": truth})

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    pd.DataFrame(rows, columns=["id", "split", "child_id", "reference"]).to_csv(
        temporary, index=False
    )
    temporary.replace(path)
    return partitions


def comparison_row(config, test):
    expected = dict(test[["id", "output"]].itertuples(index=False, name=None))
    source = predictions_path(config)
    rows = read_prediction_rows(source)
    observed = {row["id"]: row["truth"] for row in rows}
    if len(observed) != len(rows) or observed != expected:
        raise ValueError(f"Predictions do not match the frozen test set in {source}")
    metrics_path = config["results_dir"] / "metrics.json"
    metrics_bytes = metrics_path.read_bytes()
    metrics = json.loads(metrics_bytes)
    predictions_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if metrics["scoring"]["fingerprints"]["predictions"] != predictions_sha:
        raise ValueError(f"Report and saved predictions disagree in {metrics_path}")
    raw = metrics[baseline_system(config)]
    corrected = metrics[GENSEC_SYSTEM]
    oracle = metrics["oracle_nbest"]
    if any(system["utterances"] != len(expected) for system in (raw, corrected, oracle)):
        raise ValueError(f"Scored utterances do not match the frozen test set in {metrics_path}")
    gain = raw["wer"] - corrected["wer"]
    return {
        "model": config["asr_model_id"],
        "model_revision": config.get("pasketti_revision", ""),
        "utterances": len(expected),
        "reference_words": raw["reference_words"],
        "wer_1best": raw["wer"],
        "wer_corrected": corrected["wer"],
        "wer_oracle": oracle["wer"],
        "absolute_gain_pp": 100 * gain,
        "relative_gain": gain / raw["wer"] if raw["wer"] else "",
        "predictions_sha256": predictions_sha,
        "metrics_sha256": hashlib.sha256(metrics_bytes).hexdigest(),
    }


def write_comparison(configs, test, manifest, output):
    rows = [comparison_row(config, test) for config in configs]
    if len({row["reference_words"] for row in rows}) != 1:
        raise ValueError("Reference word counts differ across recognizers")
    manifest_bytes = manifest.read_bytes()
    assignments = pd.read_csv(manifest, dtype=str)
    children = assignments.loc[assignments["split"] == "test", "child_id"].nunique()
    for row in rows:
        row.update(children=children, manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest())
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)
