"""Run a complete GenSEC experiment or a matched pair of ASR backends."""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

import build_gensec_dataset
import build_reference_map
import comparison
import evaluate
import generate_figures
import generate_nbest
import run_analysis
from config import PROJECT_ROOT, load_config, recognizer_label

REPORTS = ("metrics.json", "wer_report.txt", "analysis", "config_used.yaml")


def archive_previous_results(results_dir: Path, history_dir: Path) -> None:
    existing = [results_dir / name for name in REPORTS if (results_dir / name).exists()]
    if not existing:
        return

    written = max(path.stat().st_mtime for path in existing)
    stamp = datetime.fromtimestamp(written).strftime("%Y%m%d_%H%M%S")
    destination = history_dir / stamp
    collision = 0
    while destination.exists():
        collision += 1
        destination = history_dir / f"{stamp}_{collision}"

    destination.mkdir(parents=True)
    for path in existing:
        shutil.move(str(path), str(destination / path.name))
    print(f"Archived previous results to {destination}")


@contextmanager
def stage(number: int, name: str):
    print(f"\n===== STAGE {number}/7: {name} =====", flush=True)
    started = time.perf_counter()
    yield
    print(f"----- Stage {number}/7 finished in {time.perf_counter() - started:.1f}s -----", flush=True)


def fit_and_score(config, history, partitions=None):
    import train

    with stage(3, "BUILD GENSEC DATASET"):
        build_gensec_dataset.main(config)

    with stage(4, "TRAIN AND RUN INFERENCE"):
        train.main(config, partitions)

    results = config["results_dir"]
    results.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gensec-report-", dir=results.parent) as directory:
        pending = Path(directory)
        scoring = dict(config, results_dir=pending)
        with stage(5, "EVALUATE"):
            evaluate.main(scoring)
        with stage(6, "CHILD-LEVEL STATISTICAL ANALYSIS"):
            run_analysis.main(scoring)
        with stage(7, "GENERATE FIGURES"):
            generate_figures.main(scoring)

        if "pasketti_revision" in config:
            saved_settings = yaml.safe_load(config["config_path"].read_text(encoding="utf-8"))
            saved_settings.update(
                asr_model_id=config["asr_model_id"], asr_batch_size=config["asr_batch_size"],
                pasketti_revision=config["pasketti_revision"],
                pasketti_max_tokens=config["pasketti_max_tokens"],
            )
            (pending / "config_used.yaml").write_text(
                yaml.safe_dump(saved_settings, sort_keys=False), encoding="utf-8"
            )
        else:
            shutil.copyfile(config["config_path"], pending / "config_used.yaml")
        archive_previous_results(results, history)
        results.mkdir(parents=True, exist_ok=True)
        for filename in REPORTS:
            (pending / filename).replace(results / filename)


def pasketti_python(media_dir: Path) -> list[str]:
    runtime = os.environ.get("GENSEC_PASKETTI_RUNTIME")
    image = os.environ.get("GENSEC_PASKETTI_IMAGE")
    if not runtime or not image:
        raise SystemExit("Start Pasketti with bash_scripts/train.sh to prepare its container.")

    command = [
        runtime, "exec", "--nv", "--cleanenv",
        "--bind", str(PROJECT_ROOT), "--bind", f"{media_dir}:{media_dir}:ro",
    ]
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        command.extend(["--env", f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}"])
    return [*command, image, "python3", "-s", "-u"]


def run(mode, config, *, check_only=False):
    if not config["media_dir"].is_dir():
        raise SystemExit(f"Media directory not found: {config['media_dir']}")

    results = config["results_dir"]
    history = results.parent / "evaluation_history"
    print(f"Media: {config['media_dir']} | Run: {mode}")
    if mode != "whisper":
        decoder_python = pasketti_python(config["media_dir"])
        print("===== PASKETTI CUDA DEPENDENCY CHECK =====", flush=True)
        subprocess.run([
            *decoder_python, "-c",
            "import sys\n"
            "from pathlib import Path\n"
            "import torch\n"
            "torch.zeros(1, device='cuda').item()\n"
            "import vllm._C\n"
            "from qwen_asr import Qwen3ASRModel\n"
            "if not Path(sys.argv[1]).is_dir():\n"
            "    raise SystemExit(f'Media directory is missing inside the Pasketti container: {sys.argv[1]}')\n"
            "print('Pasketti GPU:', torch.cuda.get_device_name(0), '| PyTorch CUDA:', torch.version.cuda)",
            str(config["media_dir"]),
        ], check=True)
    if check_only:
        print("===== GENSEC STARTUP CHECK PASSED =====", flush=True)
        return
    with stage(1, "IMPORT FINALIZED AUDIO/REFERENCE PAIRS"):
        build_reference_map.main(config)

    whisper = config
    partitions = None
    if mode != "whisper":
        pasketti = generate_nbest.pasketti_config(config)
        manifest = pasketti["data_dir"] / "split_manifest.csv"
        partitions = comparison.freeze_partitions(config, manifest)

    if mode == "both":
        whisper = dict(
            config, results_dir=results / "whisper-medium",
            figure_dir=config["figure_dir"] / "whisper-medium", require_decode_success=True,
            keep_empty_hypotheses=True,
        )
    if mode in ("whisper", "both"):
        with stage(2, "GENERATE WHISPER N-BEST"):
            generate_nbest.main(whisper)
        fit_and_score(whisper, history / "whisper-medium" if mode == "both" else history, partitions)

    if mode in ("pasketti", "both"):
        import torch

        # Release memory retained by the training process before vLLM starts.
        gc.collect()
        torch.cuda.empty_cache()
        with stage(2, f"GENERATE {recognizer_label(pasketti).upper()} N-BEST"):
            subprocess.run([
                *decoder_python, str(Path(generate_nbest.__file__).resolve()),
                "--pasketti-manifest", str(manifest), "--config", str(config["config_path"]),
            ], check=True)
        pasketti["decode_ids"] = [uid for part in partitions for uid in part["id"]]
        fit_and_score(pasketti, history / "pasketti-word", partitions)

        if mode == "both":
            comparison.write_comparison(
                (whisper, pasketti), partitions.test, manifest, results / "comparison.csv"
            )

    print("\n===== GENSEC PIPELINE COMPLETE =====")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="whisper", choices=("whisper", "pasketti", "both"))
    parser.add_argument("--check", action="store_true", help="Check startup and exit before any pipeline stage")
    args = parser.parse_args()
    run(args.mode, load_config(), check_only=args.check)


if __name__ == "__main__":
    main()
