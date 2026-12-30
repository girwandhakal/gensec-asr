"""Render manuscript Figure 3 as a 400-dpi PNG."""


def render(config: dict) -> None:
    from matplotlib import pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

    figure = plt.figure(figsize=(8.4, 8.25))
    axes = figure.add_axes([0, 0, 1, 1], xlim=(0, 100), ylim=(0, 100))
    axes.axis("off")
    ink, gray, blue, orange = "#182C36", "#425660", "#286271", "#88481E"
    neutral, greedy_fill, sample_fill = "#F5F8F9", "#EBF4F5", "#FAF0E8"

    def label(x, y, text, size=9, bold=False, align="center", color=ink):
        axes.text(x, y, text, fontsize=2.2 * size, fontweight="bold" if bold else "normal",
                  ha=align, va="center", color=color)

    def frame(x, y, width, height, color=gray, fill=neutral, style="solid"):
        axes.add_patch(FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=0,rounding_size=.8",
            edgecolor=color, facecolor=fill, linewidth=.9, linestyle=style,
        ))

    def box(x, y, width, height, title, detail="", color=gray, fill=neutral, title_size=9.1):
        frame(x, y, width, height, color, fill)
        label(x + width / 2, y + height * (.75 if detail else .5), title, title_size, True)
        if detail:
            label(x + width / 2, y + height * .30, detail, 8.3)

    def line(points, color=gray):
        xs, ys = zip(*points)
        axes.plot(xs, ys, color=color, lw=1)

    def arrow(x, y, end_x, end_y, color=gray):
        axes.add_patch(FancyArrowPatch(
            (x, y), (end_x, end_y), arrowstyle="-|>", mutation_scale=9,
            color=color, lw=1, shrinkA=0, shrinkB=0,
        ))

    box(34, 93, 32, 5.5, "Audio Clip")
    frame(1.4, 34.2, 97.2, 55.3, fill="none", style=(0, (1, 2)))
    label(50, 86.7, "Whisper model internals", 9.2, True)
    box(3, 75, 26, 8.5, "Log-Mel\nspectrogram")
    box(31, 75, 17.5, 8.5, "Encoder")
    box(50.5, 75, 17.5, 8.5, "Decoder")
    box(70, 75, 27, 8.5, "Next-token\nprobabilities")
    line([(50, 93), (50, 91), (16, 91)])
    arrow(16, 91, 16, 83.5)
    for start, end in [(29, 31), (48.5, 50.5), (68, 70)]:
        arrow(start, 79.25, end, 79.25)

    line([(83.5, 75), (83.5, 73.85), (50, 73.85)])
    arrow(50, 73.85, 50, 72.25)
    axes.add_patch(Polygon(
        [(50, 72.25), (73, 64), (50, 57.3), (27, 64)],
        closed=True, facecolor=neutral, edgecolor=gray, lw=.9,
    ))
    label(50, 64, "Baseline or\nhypotheses?", 9.4, True)
    for center, tip, color in [(25, 27, blue), (75, 73, orange)]:
        line([(tip, 64), (center, 64)], color)
        arrow(center, 64, center, 56.8, color)

    label(23, 67.7, "Baseline", 8.6, color=blue)
    label(78, 67.7, "Hypotheses", 8.6, color=orange)

    box(2.25, 43.5, 45.5, 13.3, "Greedy decoding",
        "Choose the most probable\ntoken at each step", blue, greedy_fill)
    box(52.25, 43.5, 45.5, 13.3, "Sampling",
        "Randomly draw\nthe next token",
        orange, sample_fill)
    arrow(25, 43.5, 25, 41.5, blue)
    arrow(75, 43.5, 75, 41.5, orange)
    box(2.25, 34.9, 45.5, 6.8, "One baseline transcript", color=blue, fill=greedy_fill, title_size=8.3)
    box(52.25, 34.9, 45.5, 6.8, "Ten sampled transcripts", color=orange, fill=sample_fill, title_size=8.3)

    line([(25, 34.9), (25, 33.5), (50, 33.5)], blue)
    line([(75, 34.9), (75, 33.5), (50, 33.5)], orange)
    arrow(50, 33.5, 50, 32.5)
    box(25, 22.8, 50, 9.7, "Build correction dataset", "Hypotheses + target")
    arrow(50, 22.8, 50, 19.8)

    # Example from the saved correction dataset, record a1d67ebd_682893_683954_185.
    label(3, 21.8, "Example", 9.6, True, "left")
    frame(3, 1.2, 94, 18.6)
    line([(51, 2.7), (51, 18.25)], "#A8B7BF")
    label(6, 16.7, "Input (hypotheses)", 9.6, True, "left")
    label(54, 16.7, "Target (ground truth)", 9.6, True, "left")
    hypotheses = ["i see a board", "i see a boy", "i see a bird"]
    for index, (y, hypothesis) in enumerate(zip([12.45, 8.45, 4.45], hypotheses), start=1):
        label(6, y, f"{index}.  {hypothesis}", align="left")
    label(54, 12.45, "i see a boy", align="left")

    output = config["figure_dir"] / "figure_3_whisper_decoding.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(output, dpi=400)
    finally:
        plt.close(figure)
    print(f"Wrote {output}")
