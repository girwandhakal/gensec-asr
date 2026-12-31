"""
What this file is for:
Stage 4. Fine-tunes FLAN-T5 to read a list of competing ASR hypotheses and
write the corrected transcript, then runs it on the held-out test split.

High-level role in the pipeline:
This is the correction model itself. It can do three things the acoustic model
cannot: prefer the reading most hypotheses agree on, splice the right words
out of different candidates, and fall back on what English usually sounds
like.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    enable_full_determinism,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from child_splits import ChildSplits, make_splits, write_splits
from config import ZERO_SHOT, load_config, predictions_path
from text import collapse_whitespace


def get_instruction(config: dict) -> str:
    instruction = str(config.get("instruction", "")).strip()
    if not instruction:
        raise ValueError("Missing non-empty 'instruction' in config")
    return instruction


def normalize_hypothesis(text: str) -> str:
    return collapse_whitespace(str(text or "").lower())


def hypotheses_block(hypotheses: list[str]) -> str:
    numbered = "\n".join(f"{i}. {text}" for i, text in enumerate(hypotheses, start=1))
    return f"Hypotheses:\n{numbered}"


def build_nbest_prompt(hypotheses: list[str], instruction: str) -> str:
    return f"{instruction}\n\n{hypotheses_block(hypotheses)}"


def build_inference_prompt(hypotheses, tokenizer, config):
    """Fit the training prompt format by dropping trailing candidates as needed."""
    instruction = get_instruction(config)
    retained = len(hypotheses)
    while True:
        prompt = build_nbest_prompt(hypotheses[:retained], instruction)
        tokens = len(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        if tokens <= config["max_source_length"] or retained <= config["min_hypotheses"]:
            return prompt, retained, tokens
        retained -= 1


def load_examples(config: dict) -> pd.DataFrame:
    """Preserve finalized targets; normalize only input hypotheses."""
    frame = pd.DataFrame(json.loads(config["processed_path"].read_text(encoding="utf-8")))

    rows = []
    for example in frame.to_dict("records"):
        target = example["output"]
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f"Invalid finalized reference for {example['id']}")
        hypotheses = [h for h in (normalize_hypothesis(h) for h in example["input"]) if h]
        # Deduplicate again: two hypotheses can collide once lowercased.
        hypotheses = list(dict.fromkeys(hypotheses))

        if len(hypotheses) >= config["min_hypotheses"]:
            rows.append({"id": example["id"], "input": hypotheses, "output": target})

    print(f"Examples after normalizing: {len(rows):,} of {len(frame):,}")
    return pd.DataFrame(rows)


class AbortOnDeadTraining(TrainerCallback):
    """Stop the job the moment the optimizer stops updating weights.

    A NaN gradient norm, or a loss of exactly 0.0, means the scaler is
    discarding every step and the run cannot learn anything. Left alone that
    still costs a full walltime and produces a checkpoint identical to the
    pretrained model, which is indistinguishable from a bad result until you
    read the log. Fail loudly instead.
    """

    def __init__(self, grace_steps: int = 100):
        self.grace_steps = grace_steps

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or state.global_step < self.grace_steps:
            return

        grad_norm = logs.get("grad_norm")
        if grad_norm is not None and math.isnan(float(grad_norm)):
            raise RuntimeError(
                f"Gradient norm is NaN at step {state.global_step}. No weights are "
                "being updated - check the training precision (T5 needs bf16 or fp32, "
                "never fp16)."
            )

        loss = logs.get("loss")
        if loss is not None and float(loss) == 0.0:
            raise RuntimeError(
                f"Training loss is exactly 0.0 at step {state.global_step}. That is a "
                "dead run, not a converged one - check the training precision."
            )


def fine_tune(splits: ChildSplits, tokenizer, config):
    instruction = get_instruction(config)

    def tokenize(batch):
        prompts = [build_nbest_prompt(h, instruction) for h in batch["input"]]
        model_inputs = tokenizer(
            prompts, max_length=config["max_source_length"], truncation=True
        )
        model_inputs["labels"] = tokenizer(
            text_target=batch["output"], max_length=config["max_target_length"], truncation=True
        )["input_ids"]
        return model_inputs

    if splits.validation.empty:
        raise ValueError("No validation children available after group/corpus stratification")
    datasets = {}
    for name, frame in (("train", splits.train), ("validation", splits.validation)):
        dataset = Dataset.from_pandas(frame[["input", "output"]], preserve_index=False)
        datasets[name] = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)
    print(f"Fine-tune on {len(splits.train):,} | validate on {len(splits.validation):,}")

    work_dir = Path(config["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)
    for stale in work_dir.glob("checkpoint-*"):
        shutil.rmtree(stale)

    model = AutoModelForSeq2SeqLM.from_pretrained(
        config["gensec_model_id"],
        revision=config.get("gensec_model_revision"),
    )
    arguments = Seq2SeqTrainingArguments(
        output_dir=str(config["work_dir"]),
        per_device_train_batch_size=config["train_batch_size"],
        per_device_eval_batch_size=config["eval_batch_size"],
        learning_rate=config["learning_rate"],
        num_train_epochs=config["num_train_epochs"],
        save_strategy="epoch",
        eval_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        warmup_ratio=0.1,
        logging_steps=100,
        # NOT fp16. T5 was pretrained in bfloat16 and overflows fp16's range:
        # the gradient scaler then skips every optimizer step, so the loss logs
        # as exactly 0.0, the LR never decays, and five epochs of training
        # change no weights at all. That is what happened on 2026-08-25.
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        group_by_length=True,
        dataloader_num_workers=0,
        report_to=[],
        seed=config["seed"],
        data_seed=config["seed"],
        full_determinism=True,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=arguments,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        callbacks=[AbortOnDeadTraining(), EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()

    final_checkpoint = config["work_dir"] / "final_checkpoint"
    trainer.save_model(str(final_checkpoint))
    tokenizer.save_pretrained(str(final_checkpoint))
    print(f"Saved model to {final_checkpoint}")

    for checkpoint in work_dir.glob("checkpoint-*"):
        shutil.rmtree(checkpoint)

    return model


def hypothesis_length_cap(batch: list[dict], tokenizer, config: dict) -> int:
    longest = max(
        (
            len(tokenizer(text, add_special_tokens=False)["input_ids"])
            for example in batch
            for text in example["input"]
        ),
        default=0,
    )
    return max(
        1,
        min(
            int(longest * config["generation_length_slack"]),
            config["max_target_length"],
        ),
    )


def run_inference(model, tokenizer, test_frame, config) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    # Batch examples of similar hypothesis length to reduce padding.
    tests = sorted(
        test_frame.to_dict("records"),
        key=lambda e: max((len(h.split()) for h in e["input"]), default=0),
    )

    # Beam search holds num_beams sequences in flight per row, and reordering
    # the cache between steps allocates a second copy of it - so generation
    # needs a far smaller batch than the teacher-forced eval pass does. Sharing
    # one number with eval_batch_size is what put a T4 out of memory.
    batch_size = config["generation_batch_size"]

    rows = []
    for start in range(0, len(tests), batch_size):
        batch = tests[start:start + batch_size]
        built = [
            build_inference_prompt(example["input"], tokenizer, config)
            for example in batch
        ]

        inputs = tokenizer(
            [prompt for prompt, _, _ in built],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config["max_source_length"],
        ).to(device)

        generate_kwargs = {
            "max_new_tokens": hypothesis_length_cap(batch, tokenizer, config),
            "num_beams": config["num_beams"],
            "do_sample": False,
        }
        if config.get("no_repeat_ngram_size", 0) > 0:
            generate_kwargs["no_repeat_ngram_size"] = config["no_repeat_ngram_size"]
        if config.get("repetition_penalty", 1.0) != 1.0:
            generate_kwargs["repetition_penalty"] = config["repetition_penalty"]

        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                **generate_kwargs,
            )
        predictions = tokenizer.batch_decode(generated, skip_special_tokens=True)

        for example, (_, hyps, tokens), prediction in zip(
            batch, built, predictions, strict=True
        ):
            cleaned_pred = collapse_whitespace(prediction)

            one_best = example["input"][0] if example["input"] else ""
            rows.append({
                "id": example["id"],
                "input": " | ".join(example["input"]),
                "one_best": one_best,
                "input_token_count": tokens,
                "retained_input_hypotheses": hyps,
                "truth": example["output"],
                "prediction": cleaned_pred,
            })

        if start % (batch_size * 20) == 0:
            print(f"  [{ZERO_SHOT}] {min(start + len(batch), len(tests)):,}/{len(tests):,}")

    output_path = predictions_path(config)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"Wrote {output_path}")


def main(config: dict | None = None) -> None:
    config = config or load_config()

    if not config["processed_path"].is_file():
        raise SystemExit(f"Missing dataset: {config['processed_path']}")

    metadata = {}
    if config["metadata_path"].is_file():
        metadata = json.loads(config["metadata_path"].read_text(encoding="utf-8"))
    if not metadata:
        raise SystemExit(
            f"Missing metadata: {config['metadata_path']}. The split is stratified by "
            "LT/TD group, so it cannot be built without it - run stage 1 first."
        )

    examples = load_examples(config)
    splits = make_splits(examples, config, metadata)
    write_splits(splits, config["splits_dir"])

    enable_full_determinism(config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(
        config["gensec_model_id"],
        revision=config.get("gensec_model_revision"),
    )
    model = fine_tune(splits, tokenizer, config)

    print(f"===== inference: {ZERO_SHOT} =====")
    run_inference(model, tokenizer, splits.test, config)


if __name__ == "__main__":
    main()
