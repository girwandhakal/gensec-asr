"""Run the full 7-stage GenSEC Whisper + FLAN-T5 pipeline."""

from __future__ import annotations

import shutil
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import build_gensec_dataset
import build_reference_map
import evaluate
import generate_figures
import generate_nbest
import run_analysis
from config import load_config

REPORTS = ("metrics.json", "wer_report.txt", "analysis", "config_used.yaml")


def archive_previous_results(results_dir: Path, history_dir: Path) -> None:
    """Move any existing report bundle into a timestamped folder under `history_dir`."""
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
    """Print banner and wall-clock duration for one pipeline stage."""
    print(f"\n===== STAGE {number}/7: {name} =====", flush=True)
    started = time.perf_counter()
    yield
    print(f"----- Stage {number}/7 finished in {time.perf_counter() - started:.1f}s -----", flush=True)


def fit_and_score(config: dict, history: Path) -> None:
    """Run Stages 3-7, staging report outputs atomically before replacing results."""
    # Imported lazily so importing run_pipeline for tests/utilities avoids loading torch.
    import train

    with stage(3, "BUILD GENSEC DATASET"):
        build_gensec_dataset.main(config)

    with stage(4, "TRAIN AND RUN INFERENCE"):
        train.main(config)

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

        shutil.copyfile(config["config_path"], pending / "config_used.yaml")
        archive_previous_results(results, history)
        results.mkdir(parents=True, exist_ok=True)
        for filename in REPORTS:
            (pending / filename).replace(results / filename)


def run(config: dict) -> None:
    """Execute Stages 1-7 end to end."""
    if not config["media_dir"].is_dir():
        raise SystemExit(f"Media directory not found: {config['media_dir']}")

    results = config["results_dir"]
    history = results.parent / "evaluation_history"
    print(f"Media: {config['media_dir']}")

    with stage(1, "IMPORT FINALIZED AUDIO/REFERENCE PAIRS"):
        build_reference_map.main(config)

    with stage(2, "GENERATE WHISPER N-BEST"):
        generate_nbest.main(config)

    fit_and_score(config, history)
    print("\n===== GENSEC PIPELINE COMPLETE =====")


def main() -> None:
    run(load_config())


if __name__ == "__main__":
    main()
