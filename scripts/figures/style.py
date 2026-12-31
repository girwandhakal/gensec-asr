"""Shared style and save helper for the evaluation figures."""

from pathlib import Path

PLOT_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "mathtext.fontset": "dejavuserif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
}


def save_figure(figure, output_path: Path, dpi: int, *, facecolor: str | None = None) -> None:
    """Create parent dirs, save `figure`, always close it, and report the path."""
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {"dpi": dpi}
    if facecolor is not None:
        kwargs["facecolor"] = facecolor
    try:
        figure.savefig(output_path, **kwargs)
    finally:
        plt.close(figure)
    print(f"Wrote {output_path}")
