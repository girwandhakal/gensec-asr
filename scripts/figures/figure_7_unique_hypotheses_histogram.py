"""Plot distinct transcripts in the raw Whisper sampling pools."""

import json
from collections import Counter
from pathlib import Path

from text import normalize_prediction_for_scoring

from .style import PLOT_STYLE


def inspect_sample_pools(config: dict) -> tuple[Counter, dict]:
    """Return histogram counts only when every decoded clip has a full pool."""
    nbest_path = config.get("nbest_path")
    samples_path = config.get("whisper_samples_path")
    if not nbest_path or not samples_path or not nbest_path.is_file() or not samples_path.is_file():
        return Counter(), {"available": False, "reason": "raw_sample_cache_unavailable"}

    nbest = json.loads(nbest_path.read_text(encoding="utf-8"))
    samples = json.loads(samples_path.read_text(encoding="utf-8"))
    expected = config["asr_sample_pool_size"]
    missing = nbest.keys() - samples.keys()
    incomplete = sum(
        not isinstance(samples[uid].get("sampled_texts"), list)
        or len(samples[uid]["sampled_texts"]) != expected
        for uid in nbest.keys() & samples.keys()
    )
    status = {
        "available": not missing and not incomplete,
        "decoded_clips": len(nbest),
        "complete_raw_sample_pools": len(nbest) - len(missing) - incomplete,
        "missing_raw_sample_pools": len(missing),
        "incomplete_raw_sample_pools": incomplete,
        "sample_pool_size": expected,
    }
    if not status["available"]:
        status["reason"] = "raw_sample_coverage_incomplete"
        return Counter(), status

    counts = Counter()
    for utterance_id in nbest:
        pool = samples[utterance_id]["sampled_texts"]
        # Use the same transcript equivalence rule as n-best selection.
        distinct = {normalize_prediction_for_scoring(text) for text in pool}
        counts[len(distinct - {""})] += 1
    return counts, status


def save_unique_sample_histogram(
    counts: Counter, pool_size: int, output_path: Path, recognizer: str = "Whisper"
) -> None:
    """Draw the number of utterances with each possible unique-sample count."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    values = [counts.get(number, 0) for number in range(pool_size + 1)]
    with plt.rc_context(PLOT_STYLE):
        figure, axes = plt.subplots(figsize=(7.2, 4.5))
        figure.subplots_adjust(left=0.15, right=0.97, top=0.96, bottom=0.16)
        axes.bar(range(pool_size + 1), values, color="0.35", edgecolor="0.15", width=0.75)
        axes.set_xticks(range(pool_size + 1))
        axes.set_xlabel(f"Unique hypotheses among {pool_size} {recognizer} samples")
        axes.set_ylabel("Utterances")
        axes.yaxis.set_major_locator(MaxNLocator(integer=True))
        axes.grid(axis="y", color="0.9", linewidth=0.5)
        axes.set_axisbelow(True)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            figure.savefig(output_path, dpi=600, facecolor="white")
        finally:
            plt.close(figure)


def render(config: dict) -> None:
    unique_counts, sample_status = inspect_sample_pools(config)
    output_path = config["figure_dir"] / "figure_7_unique_hypotheses_histogram.png"
    counts_path = config["figure_dir"] / "unique_hypotheses_counts.json"
    if sample_status["available"]:
        pool_size = sample_status["sample_pool_size"]
        save_unique_sample_histogram(
            unique_counts, pool_size, output_path, config.get("asr_display_name", "Whisper")
        )
        print(f"Wrote {output_path}")
        counts_path.write_text(json.dumps({
            "utterances": sum(unique_counts.values()),
            "sample_pool_size": pool_size,
            "counts": {str(number): unique_counts.get(number, 0)
                       for number in range(pool_size + 1)},
        }, indent=2), encoding="utf-8")
        print(f"Wrote {counts_path}")
    else:
        output_path.unlink(missing_ok=True)
        counts_path.unlink(missing_ok=True)
        print("Skipping raw-sample histogram: "
              f"{sample_status.get('missing_raw_sample_pools', 'unknown')} missing and "
              f"{sample_status.get('incomplete_raw_sample_pools', 'unknown')} incomplete pools")
    status_path = config["figure_dir"] / "unique_hypotheses_status.json"
    status_path.write_text(json.dumps(sample_status, indent=2), encoding="utf-8")
    print(f"Wrote {status_path}")
