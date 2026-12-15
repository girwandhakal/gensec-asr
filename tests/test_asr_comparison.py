import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import comparison
import generate_nbest
import run_pipeline
from config import load_config, predictions_path


@pytest.fixture
def experiment(tmp_path):
    config = load_config()
    for key in ("data_dir", "work_dir", "results_dir", "figure_dir", "media_dir", "predictions_dir", "splits_dir"):
        config[key] = tmp_path / key
    for key in ("reference_map_path", "metadata_path", "nbest_path", "whisper_samples_path"):
        config[key] = tmp_path / f"{key}.json"
    config["media_dir"].mkdir()
    config["splits_dir"].mkdir()
    refs, metadata = {}, {}
    for name in comparison.PARTITIONS:
        uid = f"{name}_0_1000_1"
        refs[uid] = "hello"
        metadata[uid] = {"child_id": name, "audio_path": uid + ".wav"}
        (config["media_dir"] / metadata[uid]["audio_path"]).touch()
        pd.DataFrame([{"id": uid, "output": "hello"}]).to_csv(
            config["splits_dir"] / f"{name}_split.csv", index=False
        )
    config["reference_map_path"].write_text(json.dumps(refs))
    config["metadata_path"].write_text(json.dumps(metadata))
    return config


@pytest.mark.parametrize("mode", ["whisper", "pasketti", "both"])
def test_run_modes_use_canonical_whisper_paths_and_frozen_splits(experiment, monkeypatch, mode):
    calls = []
    monkeypatch.setenv("GENSEC_PASKETTI_RUNTIME", "apptainer")
    monkeypatch.setenv("GENSEC_PASKETTI_IMAGE", "/images/pasketti.sif")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None)))
    monkeypatch.setattr(run_pipeline.build_reference_map, "main", lambda _: None)
    monkeypatch.setattr(generate_nbest, "main", lambda cfg: calls.append(("whisper", cfg)))
    monkeypatch.setattr(run_pipeline.subprocess, "run", lambda args, **kw: calls.append(("pasketti", args)))
    monkeypatch.setattr(run_pipeline, "fit_and_score",
                        lambda cfg, history, parts: calls.append(("score", (cfg, parts))))
    monkeypatch.setattr(comparison, "write_comparison", lambda *args: calls.append(("pair", args)))
    run_pipeline.run(mode, experiment)
    scores = [value for name, value in calls if name == "score"]
    assert [name for name, _ in calls if name != "score"] == {
        "whisper": ["whisper"], "pasketti": ["pasketti", "pasketti"],
        "both": ["pasketti", "whisper", "pasketti", "pair"],
    }[mode]
    if mode != "pasketti":
        whisper, _ = scores[0]
        assert whisper["nbest_path"] == experiment["nbest_path"]
        assert predictions_path(whisper) == predictions_path(experiment)
        assert whisper["work_dir"] == experiment["work_dir"]
        assert whisper["results_dir"] == (
            experiment["results_dir"] if mode == "whisper" else experiment["results_dir"] / "whisper-medium"
        )
    if mode != "whisper":
        check, decode = (args for name, args in calls if name == "pasketti")
        assert check[:4] == ["apptainer", "exec", "--nv", "--cleanenv"]
        media = experiment["media_dir"]
        assert f"{media}:{media}:ro" in check
        assert "CUDA_VISIBLE_DEVICES=0" in check
        assert check[-3] == "-c"
        assert check[-1] == str(media)
        assert decode[:-5] == check[:-3]
        assert decode[-4] == "--pasketti-manifest"
        pasketti, partitions = scores[-1]
        assert pasketti["results_dir"] == experiment["results_dir"] / "pasketti-word"
        assert pasketti["decode_ids"] == [f"{name}_0_1000_1" for name in comparison.PARTITIONS]
        if mode == "both":
            assert scores[0][1] is partitions


def test_startup_check_exits_before_pipeline_stages(experiment, monkeypatch, capsys):
    monkeypatch.setenv("GENSEC_PASKETTI_RUNTIME", "apptainer")
    monkeypatch.setenv("GENSEC_PASKETTI_IMAGE", "/images/pasketti.sif")
    monkeypatch.setattr(sys, "argv", ["run_pipeline.py", "both", "--check"])
    monkeypatch.setattr(run_pipeline, "load_config", lambda: experiment)
    calls = []
    monkeypatch.setattr(run_pipeline.subprocess, "run", lambda args, *, check: calls.append(args))
    monkeypatch.setattr(run_pipeline.build_reference_map, "main",
                        lambda _: pytest.fail("Startup check entered the pipeline"))

    run_pipeline.main()

    assert len(calls) == 1
    assert "torch.zeros(1, device='cuda').item()" in calls[0][-2]
    assert "GENSEC STARTUP CHECK PASSED" in capsys.readouterr().out


def test_cached_whisper_raw_samples_rebuild_nbest_without_loading_model(experiment):
    uid = "train_0_1000_1"
    config = dict(experiment, decode_ids=[uid])
    raw = {"greedy_text": "hello", "sampled_texts": ["yellow"] * config["asr_sample_pool_size"]}
    config["whisper_samples_path"].write_text(json.dumps({uid: raw}))
    config["whisper_samples_path"].with_suffix(".signature.json").write_text(
        generate_nbest.decode_signature(config, raw_samples=True)
    )
    for _ in range(2):
        generate_nbest.generate_nbest(config)
    cached = json.loads(config["nbest_path"].read_text())
    assert [item["text"] for item in cached[uid]["nbest"]] == ["hello", "yellow"]


def test_pasketti_empty_decode_remains_cached(experiment):
    config = generate_nbest.pasketti_config(experiment)
    uid = "train_0_1000_1"
    config["decode_ids"] = [uid]
    media = config["media_dir"] / f"{uid}.wav"
    config["whisper_samples_path"].parent.mkdir(parents=True)
    samples = {
        uid: {
            "greedy_text": "", "sampled_texts": [""] * config["asr_sample_pool_size"],
            "audio": [media.name, media.stat().st_size, media.stat().st_mtime_ns],
        }
    }
    config["whisper_samples_path"].write_text(json.dumps(samples))
    config["whisper_samples_path"].with_suffix(".signature.json").write_text(
        generate_nbest.decode_signature(config, raw_samples=True)
    )
    generate_nbest.generate_nbest(config)
    generate_nbest.generate_nbest(config)
    assert json.loads(config["nbest_path"].read_text())[uid] == {"1best_text": "", "nbest": []}


def test_archive_preserves_comparison_and_other_report_sets(tmp_path):
    results, history = tmp_path / "results", tmp_path / "history"
    (results / "whisper-medium").mkdir(parents=True)
    (results / "pasketti-word").mkdir()
    (results / "comparison.csv").write_text("paired")
    (results / "metrics.json").write_text("previous")
    run_pipeline.archive_previous_results(results, history)
    assert sorted(p.name for p in results.iterdir()) == ["comparison.csv", "pasketti-word", "whisper-medium"]
    assert next(history.glob("*/metrics.json")).read_text() == "previous"


def test_mismatched_prediction_keeps_previous_comparison(experiment):
    manifest = experiment["data_dir"] / "split_manifest.csv"
    partitions = comparison.freeze_partitions(experiment, manifest)
    output = experiment["data_dir"] / "comparison.csv"
    output.write_text("previous")
    predictions_path(experiment).parent.mkdir()
    predictions_path(experiment).write_text("id,truth,prediction\ntest_0_1000_1,mismatch,hello\n")
    with pytest.raises(ValueError, match="do not match the frozen test set"):
        comparison.write_comparison([experiment], partitions.test, manifest, output)
    assert output.read_text() == "previous"


def test_comparison_records_matched_scores_and_provenance(experiment):
    manifest = experiment["data_dir"] / "split_manifest.csv"
    partitions = comparison.freeze_partitions(experiment, manifest)
    output = experiment["data_dir"] / "comparison.csv"
    pasketti = generate_nbest.pasketti_config(experiment)
    for config, baseline, wer in (
        (experiment, "whisper_1best", 0.5), (pasketti, "pasketti_1best", 0.25)
    ):
        predictions = predictions_path(config)
        predictions.parent.mkdir(parents=True)
        predictions.write_text("id,truth,prediction\ntest_0_1000_1,hello,hello\n")
        score = {"utterances": 1, "reference_words": 1}
        config["results_dir"].mkdir(parents=True, exist_ok=True)
        (config["results_dir"] / "metrics.json").write_text(json.dumps({
            baseline: dict(score, wer=wer),
            "gensec_zero_shot": dict(score, wer=0),
            "oracle_nbest": dict(score, wer=0),
            "scoring": {"fingerprints": {
                "predictions": hashlib.sha256(predictions.read_bytes()).hexdigest(),
            }},
        }))
    comparison.write_comparison((experiment, pasketti), partitions.test, manifest, output)
    rows = pd.read_csv(output)
    assert rows["absolute_gain_pp"].tolist() == [50, 25]
    assert rows["children"].tolist() == [1, 1]
    assert rows["manifest_sha256"].nunique() == 1
