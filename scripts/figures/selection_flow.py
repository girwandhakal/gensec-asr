"""Draw the retained and removed counts in a sequential selection flow."""

from collections.abc import Sequence
from pathlib import Path

from .style import save_figure


def save_selection_flow(
    input_label: str,
    initial: int,
    steps: Sequence[tuple[str, str, int]],
    output: Path,
    *,
    font_scale: float = 1,
    figsize: tuple[float, float] = (10, 3.5),
    percentage_separator: str = " ",
) -> None:
    if initial <= 0 or any(removed < 0 for _, _, removed in steps):
        raise ValueError("Selection flow requires a positive input count and nonnegative removals")
    if sum(removed for _, _, removed in steps) > initial:
        raise ValueError("Selection flow removes more rows than it starts with")

    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Patch

    retained_color, removed_color, ink = "#376878", "#c38a60", "#20323a"
    font_size = plt.rcParams["font.size"] * font_scale
    legend_font_size = FontProperties(size=plt.rcParams["legend.fontsize"]).get_size_in_points()
    figure, axes = plt.subplots(figsize=figsize, layout="constrained")
    axes.set(xlim=(-0.58, len(steps) + .58), ylim=(-2.0 - 1.1 * (font_scale - 1), 0.64))
    axes.set_axis_off()
    axes.text(0, .38, input_label, ha="center", va="bottom", fontsize=font_size)
    axes.text(0, .09, f"{initial:,}", ha="center", weight="bold", color=ink, fontsize=font_size)
    entering = initial

    for index, (stage, reason, removed) in enumerate(steps):
        retained = entering - removed
        kept_height = retained / initial
        drop_height = removed / initial
        axes.fill_between([index, index + 1], -kept_height, 0, color=retained_color, linewidth=0)
        axes.vlines(index, -entering / initial, 0, color=ink, lw=1.3, zorder=3)
        axes.text(index + 1, .38, stage, ha="center", va="bottom", fontsize=font_size)
        axes.text(index + 1, .09, f"{retained:,}", ha="center", weight="bold",
                  color=ink, fontsize=font_size)
        if removed:
            # Smoothstep (3t^2 - 2t^3) draws an S-shaped ribbon for removed utterances.
            t = np.linspace(0, 1, 100)
            x = index + .78 * t
            top = -kept_height + (-1.32 + drop_height + kept_height) * (3 * t**2 - 2 * t**3)
            axes.fill_between(x, top - drop_height, top, color=removed_color, linewidth=0)
            # Keep tiny nonzero removals visible as a dotted hairline.
            if drop_height < .003:
                axes.plot(x, top - drop_height / 2, color=ink, lw=.8, linestyle=":")
            label = f"{reason}\n{removed:,}{percentage_separator}({removed / entering:.2%})"
        else:
            label = "No removals"
        axes.text(index + .72, -1.40, label, ha="center", va="top",
                  fontsize=9 * font_scale, color=ink)
        entering = retained

    axes.vlines(len(steps), -entering / initial, 0, color=ink, lw=1.3)
    axes.legend(
        handles=[Patch(color=retained_color, label="Retained"),
                 Patch(color=removed_color, label="Removed")],
        loc="lower left", ncols=2, frameon=False, fontsize=legend_font_size * font_scale,
    )
    save_figure(figure, output, dpi=300)
