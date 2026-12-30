"""Plot pooled WER by reference length."""

import math
from pathlib import Path

from config import GENSEC_SYSTEM, recognizer_label

from .style import PLOT_STYLE


def figure_rows(metrics: dict, baseline_key="whisper_1best") -> list[dict]:
    """Validate the two systems before putting them on the same plot."""
    if "by_reference_length" not in metrics:
        raise ValueError("Reference-length metrics are missing; rerun scripts/evaluate.py first.")

    rows = []
    for bucket in metrics["by_reference_length"]:
        baseline = bucket["systems"][baseline_key]
        corrected = bucket["systems"][GENSEC_SYSTEM]
        if (baseline["utterances"], baseline["reference_words"]) != (
            corrected["utterances"], corrected["reference_words"]
        ):
            raise ValueError(f"Systems have different reference counts in {bucket['label']}")

        if not baseline["utterances"]:
            continue

        values = [baseline["wer"] * 100, corrected["wer"] * 100]
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError(f"Invalid WER in {bucket['label']}")

        rows.append({
            "label": bucket["label"].replace("-", "–"),
            "utterances": baseline["utterances"],
            "whisper": values[0],
            "corrected": values[1],
        })

    if not rows:
        raise ValueError("No evaluated utterances are available for the figure.")

    for name in (baseline_key, GENSEC_SYSTEM):
        if sum(row["utterances"] for row in rows) != metrics[name]["utterances"]:
            raise ValueError(f"Reference-length counts do not cover all {name} utterances")

    return rows


def save_reference_length_figure(rows: list[dict], output_path: Path, model_label: str = "Whisper + LLM", baseline_label: str = "Whisper") -> None:
    """Export a grayscale APA-style figure as a 600-dpi PNG."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    with plt.rc_context(PLOT_STYLE):
        figure, axes = plt.subplots(figsize=(7.2, 4.5))
        # Figure numbers and titles belong in the manuscript, outside the image.
        figure.subplots_adjust(left=0.20, right=0.97, top=0.86, bottom=0.15)

        for position, row in enumerate(rows):
            axes.plot(
                [row["whisper"], row["corrected"]], [position, position],
                color="0.55", linewidth=1, zorder=2,
            )
            axes.scatter(
                row["whisper"], position, s=38, facecolor="0.15", edgecolor="0.15",
                label=baseline_label if position == 0 else None, zorder=3,
            )
            axes.scatter(
                row["corrected"], position, s=38, facecolor="white", edgecolor="0.15",
                linewidth=1.2, label=model_label if position == 0 else None,
                zorder=3,
            )

            # Separate the value labels vertically when the two estimates are close.
            for key, offset, alignment in (
                ("whisper", 8, "bottom"), ("corrected", -8, "top")
            ):
                axes.annotate(
                    f"{row[key]:.2f}", (row[key], position), xytext=(0, offset),
                    textcoords="offset points", ha="center", va=alignment, fontsize=10.5,
                )

        labels = [f"{row['label']}\n($n$ = {row['utterances']:,})" for row in rows]
        axes.set_yticks(range(len(rows)), labels)
        axes.set_ylim(len(rows) - 0.4, -0.6)
        axes.tick_params(axis="y", length=0, pad=9)
        axes.set_xlabel("Word error rate (%)", labelpad=8)

        # Insertions can push WER past 100%; leave room for the largest label.
        largest = max(max(row["whisper"], row["corrected"]) for row in rows)
        axes.set_xlim(0, max(20, math.ceil((largest + 8) / 10) * 10))
        axes.xaxis.set_major_locator(MultipleLocator(20))
        axes.spines["bottom"].set_color("0.6")
        axes.grid(axis="y", color="0.9", linewidth=0.5)
        axes.set_axisbelow(True)
        axes.legend(
            loc="lower right", bbox_to_anchor=(1, 1.05), frameon=False,
            ncol=2, fontsize=10.5, handletextpad=0.4, columnspacing=1.3,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            figure.savefig(output_path, dpi=600, facecolor="white")
        finally:
            plt.close(figure)


def render(config: dict, rows: list[dict], model_label: str) -> None:
    output_path = config["figure_dir"] / "figure_6_wer_by_reference_length.png"
    save_reference_length_figure(rows, output_path, model_label, recognizer_label(config))
    print(f"Wrote {output_path}")
