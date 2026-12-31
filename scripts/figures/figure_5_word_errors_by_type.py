"""Plot total substitutions, deletions, and insertions."""

from pathlib import Path

from config import BASELINE_SYSTEM, GENSEC_SYSTEM, RECOGNIZER_LABEL

from .style import PLOT_STYLE, save_figure


def error_type_rows(metrics: dict, model_label: str = "Whisper + LLM") -> list[dict]:
    """Check the stacked counts against the totals reported by evaluation."""
    rows = []
    for name, label in (
        (BASELINE_SYSTEM, RECOGNIZER_LABEL), (GENSEC_SYSTEM, model_label)
    ):
        result = metrics[name]
        counts = [result[key] for key in ("substitutions", "deletions", "insertions")]
        if any(type(count) is not int or count < 0 for count in counts):
            raise ValueError(f"Invalid word-error counts for {name}")
        if sum(counts) != result["total_errors"]:
            raise ValueError(f"Word-error counts do not sum to the total for {name}")

        rows.append({"label": label, "counts": counts, "total": result["total_errors"]})

    baseline, corrected = metrics[BASELINE_SYSTEM], metrics[GENSEC_SYSTEM]
    if (baseline["utterances"], baseline["reference_words"]) != (
        corrected["utterances"], corrected["reference_words"]
    ):
        raise ValueError("Systems have different reference counts for the word-error figure")

    return rows


def save_error_type_figure(rows: list[dict], output_path: Path) -> None:
    """Stack substitutions, deletions, and insertions for the two systems."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    with plt.rc_context(PLOT_STYLE):
        figure, axes = plt.subplots(figsize=(7.2, 3.4))
        figure.subplots_adjust(left=0.25, right=0.97, top=0.80, bottom=0.22)

        # Keep the same shades in the bars and legend; light segments use dark text.
        categories = [
            ("Substitutions", "0.15", "white"),
            ("Deletions", "0.48", "white"),
            ("Insertions", "0.78", "0.15"),
        ]
        for position, row in enumerate(rows):
            left = 0
            for count, (label, shade, text_color) in zip(row["counts"], categories):
                axes.barh(
                    position, count, left=left, height=0.5, color=shade,
                    edgecolor="white", linewidth=0.5,
                    label=label if position == 0 else None,
                )
                if count:
                    axes.text(
                        left + count / 2, position, f"{count:,}",
                        ha="center", va="center", color=text_color, fontsize=10,
                    )
                left += count

            axes.annotate(
                f"{row['total']:,}", (row["total"], position), xytext=(7, 0),
                textcoords="offset points", va="center", weight="bold", fontsize=11,
            )

        largest = max(row["total"] for row in rows)
        axes.set_xlim(0, max(1, largest * 1.18))
        axes.set_ylim(len(rows) - 0.4, -0.6)
        axes.set_yticks(range(len(rows)), [row["label"] for row in rows])
        axes.tick_params(axis="y", length=0, pad=9)
        axes.set_xlabel("Word errors", labelpad=8)
        axes.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        axes.xaxis.set_major_formatter(FuncFormatter(
            lambda value, _: f"{value / 1000:g}k" if largest >= 1000 else f"{value:,.0f}"
        ))
        axes.spines["bottom"].set_color("0.6")
        axes.grid(axis="x", color="0.9", linewidth=0.5)
        axes.set_axisbelow(True)
        axes.legend(
            loc="lower left", bbox_to_anchor=(0, 1.05), frameon=False,
            ncol=3, fontsize=10, handlelength=1, handletextpad=0.5, columnspacing=1.2,
        )

        save_figure(figure, output_path, dpi=600, facecolor="white")


def render(config: dict, rows: list[dict]) -> None:
    output_path = config["figure_dir"] / "figure_5_word_errors_by_type.png"
    save_error_type_figure(rows, output_path)
