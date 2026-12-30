"""Plot absolute pooled WER changes by corpus."""

import math
from pathlib import Path

from config import GENSEC_SYSTEM

from .style import PLOT_STYLE


def corpus_rows(metrics: dict, baseline_key="whisper_1best") -> list[dict]:
    """Order corpora by absolute improvement, with all test utterances included."""
    if not metrics.get("by_corpus"):
        raise ValueError("Corpus metrics are missing; rerun scripts/evaluate.py first.")

    rows = []
    for corpus in metrics["by_corpus"]:
        baseline = corpus["systems"][baseline_key]
        corrected = corpus["systems"][GENSEC_SYSTEM]
        if (baseline["utterances"], baseline["reference_words"]) != (
            corrected["utterances"], corrected["reference_words"]
        ):
            raise ValueError(f"Systems have different reference counts in {corpus['corpus']}")

        reduction = 100 * (baseline["wer"] - corrected["wer"])
        if not math.isfinite(reduction):
            raise ValueError(f"Invalid WER change in {corpus['corpus']}")
        rows.append({
            "corpus": corpus["corpus"], "children": corpus["children"],
            "utterances": baseline["utterances"],
            "reference_words": baseline["reference_words"], "reduction": reduction,
        })

    baseline = metrics[baseline_key]
    if (sum(row["utterances"] for row in rows), sum(row["reference_words"] for row in rows)) != (
        baseline["utterances"], baseline["reference_words"]
    ):
        raise ValueError("Corpus counts do not cover all evaluated utterances and reference words")

    return sorted(rows, key=lambda row: (-row["reduction"], row["corpus"]))


def save_corpus_figure(rows: list[dict], output_path: Path) -> None:
    """Show pooled WER reductions; negative bars indicate worse corrected WER."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    # Give each corpus enough vertical space even when the dataset grows.
    height = max(3.4, 0.4 * len(rows) + 1.2)
    with plt.rc_context(PLOT_STYLE):
        figure, axes = plt.subplots(figsize=(7.2, height))
        figure.subplots_adjust(left=0.43, right=0.97, top=0.96, bottom=0.18)

        for position, row in enumerate(rows):
            value = row["reduction"]
            axes.barh(
                position, value, height=0.65,
                color="0.15" if value >= 0 else "0.8", edgecolor="0.2", linewidth=0.5,
            )
            axes.annotate(
                f"{value:+.1f}", (value, position),
                xytext=(5 if value >= 0 else -5, 0), textcoords="offset points",
                ha="left" if value >= 0 else "right", va="center", fontsize=10,
            )

        labels = [
            f"{row['corpus']} ({row['children']} "
            f"{'child' if row['children'] == 1 else 'children'}; "
            f"{row['utterances']:,} utterances)"
            for row in rows
        ]
        axes.set_yticks(range(len(rows)), labels, fontsize=10)
        axes.tick_params(axis="y", length=0, pad=8)
        axes.set_ylim(len(rows) - 0.4, -0.6)

        # Keep zero visible and leave room for signed labels on both sides.
        low = min(0, min(row["reduction"] for row in rows))
        high = max(0, max(row["reduction"] for row in rows))
        padding = max(0.8, (high - low) * 0.15)
        axes.set_xlim(low - padding, high + padding)
        axes.axvline(0, color="0.2", linewidth=0.8)
        axes.xaxis.set_major_locator(MaxNLocator(nbins=5))
        axes.set_xlabel("WER reduction (percentage points)", labelpad=8)
        axes.spines["bottom"].set_color("0.6")
        axes.grid(axis="x", color="0.9", linewidth=0.5)
        axes.set_axisbelow(True)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            figure.savefig(output_path, dpi=600, facecolor="white")
        finally:
            plt.close(figure)


def render(config: dict, rows: list[dict]) -> None:
    output_path = config["figure_dir"] / "figure_4_wer_change_by_corpus.png"
    save_corpus_figure(rows, output_path)
    print(f"Wrote {output_path}")
