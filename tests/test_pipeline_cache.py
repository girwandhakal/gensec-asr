"""Regression tests for Whisper raw-sample caching and result archiving."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import generate_nbest
import run_pipeline
from config import load_config


def test_cached_whisper_raw_samples_rebuild_nbest_without_loading_model(tmp_path):
    config = load_config()
    uid = "train_0_1000_1"
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    (media_dir / f"{uid}.wav").touch()
    config.update(
        media_dir=media_dir,
        reference_map_path=tmp_path / "refs.json",
        metadata_path=tmp_path / "meta.json",
        nbest_path=tmp_path / "nbest.json",
        whisper_samples_path=tmp_path / "samples.json",
        decode_ids=[uid],
    )
    config["reference_map_path"].write_text(json.dumps({uid: "hello"}), encoding="utf-8")
    config["metadata_path"].write_text(
        json.dumps({uid: {"child_id": "train", "audio_path": f"{uid}.wav"}}),
        encoding="utf-8",
    )
    raw = {"greedy_text": "hello", "sampled_texts": ["yellow"] * config["asr_sample_pool_size"]}
    config["whisper_samples_path"].write_text(json.dumps({uid: raw}), encoding="utf-8")
    config["whisper_samples_path"].with_suffix(".signature.json").write_text(
        generate_nbest.decode_signature(config, raw_samples=True), encoding="utf-8"
    )
    for _ in range(2):
        generate_nbest.generate_nbest(config)
    cached = json.loads(config["nbest_path"].read_text(encoding="utf-8"))
    assert [item["text"] for item in cached[uid]["nbest"]] == ["hello", "yellow"]


def test_archive_preserves_other_files_in_results_dir(tmp_path):
    results, history = tmp_path / "results", tmp_path / "history"
    results.mkdir()
    (results / "notes.txt").write_text("keep", encoding="utf-8")
    (results / "metrics.json").write_text("previous", encoding="utf-8")
    run_pipeline.archive_previous_results(results, history)
    assert [p.name for p in results.iterdir()] == ["notes.txt"]
    assert next(history.glob("*/metrics.json")).read_text(encoding="utf-8") == "previous"
