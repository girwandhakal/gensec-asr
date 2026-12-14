"""Decode Pasketti Word in the isolated Qwen/vLLM environment."""

from __future__ import annotations

from text import clean_whisper_text


def load_decoder(config):
    from huggingface_hub import snapshot_download
    from qwen_asr import Qwen3ASRModel
    from qwen_asr.inference.utils import parse_asr_output
    from vllm import SamplingParams

    from generate_nbest import unique_hypotheses

    model_path = snapshot_download(
        config["asr_model_id"], revision=config["pasketti_revision"],
        ignore_patterns=["*.png", "images/*"],
    )
    budget = config["pasketti_max_tokens"]
    asr = Qwen3ASRModel.LLM(
        model_path, gpu_memory_utilization=0.85, max_new_tokens=budget,
        max_model_len=2048, max_num_seqs=config["asr_batch_size"] * config["asr_sample_pool_size"],
    )
    prompt = asr._build_text_prompt(context="", force_language="English")
    greedy = SamplingParams(temperature=0, max_tokens=budget)
    pool = config["asr_sample_pool_size"]

    def decode(audio_arrays, utterance_ids):
        import hashlib

        inputs = [{"prompt": prompt, "multi_modal_data": {"audio": [audio]}}
                  for audio in audio_arrays]
        sampling = [
            SamplingParams(
                n=pool, temperature=config["temperature"], top_p=config["top_p"],
                top_k=config["top_k"], max_tokens=budget,
                seed=int.from_bytes(
                    hashlib.sha256(f"{config['seed']}:{uid}".encode()).digest()[:4], "big"
                ),
            )
            for uid in utterance_ids
        ]

        def texts(result, count):
            if len(result.outputs) != count:
                raise RuntimeError("Pasketti returned an unexpected number of hypotheses")
            if any(output.finish_reason == "length" for output in result.outputs):
                raise RuntimeError("Pasketti reached its output token limit")
            return [parse_asr_output(output.text, user_language="English")[1]
                    for output in result.outputs]

        first = asr.model.generate(inputs, sampling_params=greedy, use_tqdm=False)
        alternatives = asr.model.generate(inputs, sampling_params=sampling, use_tqdm=False)
        rows = []
        for best, sampled in zip(first, alternatives, strict=True):
            one_best, = texts(best, 1)
            samples = texts(sampled, pool)
            rows.append({
                "1best_text": clean_whisper_text(one_best),
                "sampled_texts": samples,
                "nbest": unique_hypotheses(one_best, samples, config["num_return_sequences"]),
            })
        return rows

    return decode
