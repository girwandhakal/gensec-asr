"""Render manuscript Figure 3 as a 400-dpi PNG."""


def render(config: dict) -> None:
    from matplotlib import pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

    figure = plt.figure(figsize=(7.25, 6.65))
    axes = figure.add_axes([0, 0, 1, 1], xlim=(0, 100), ylim=(0, 100))
    axes.axis("off")
    ink, gray, blue, orange = "#182C36", "#425660", "#286271", "#88481E"
    neutral, greedy_fill, sample_fill = "#F5F8F9", "#EBF4F5", "#FAF0E8"

    def label(x, y, text, size=9, bold=False, align="center", color=ink):
        axes.text(x, y, text, fontsize=size, fontweight="bold" if bold else "normal",
                  ha=align, va="center", color=color)

    def frame(x, y, width, height, color=gray, fill=neutral, style="solid"):
        axes.add_patch(FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=0,rounding_size=.8",
            edgecolor=color, facecolor=fill, linewidth=.9, linestyle=style,
        ))

    def box(x, y, width, height, title, detail="", color=gray, fill=neutral):
        frame(x, y, width, height, color, fill)
        label(x + width / 2, y + height * (.69 if detail else .5), title, 9.7, True)
        if detail:
            label(x + width / 2, y + height * .30, detail, 8.6)

    def line(points, color=gray):
        xs, ys = zip(*points)
        axes.plot(xs, ys, color=color, lw=1)

    def arrow(x, y, end_x, end_y, color=gray):
        axes.add_patch(FancyArrowPatch(
            (x, y), (end_x, end_y), arrowstyle="-|>", mutation_scale=9,
            color=color, lw=1, shrinkA=0, shrinkB=0,
        ))

    box(34, 93, 32, 5.5, "Audio Clip")
    frame(1.4, 31.5, 97.2, 58, fill="none", style=(0, (1, 2)))
    label(50, 86, "Whisper model internals", 9.2, True)
    box(4.5, 74, 22, 8.5, "Log-Mel\nspectrogram")
    box(28.5, 74, 21.5, 8.5, "Encoder")
    box(52, 74, 21, 8.5, "Decoder")
    box(75, 74, 20.5, 8.5, "Next-token\nprobabilities")
    line([(50, 93), (50, 91), (15.5, 91)])
    arrow(15.5, 91, 15.5, 82.5)
    for start, end in [(26.5, 28.5), (50, 52), (73, 75)]:
        arrow(start, 78.25, end, 78.25)

    line([(85.25, 74), (85.25, 69), (50, 69)])
    arrow(50, 69, 50, 66.5)
    axes.add_patch(Polygon(
        [(50, 66.5), (66, 60.25), (50, 54), (34, 60.25)],
        closed=True, facecolor=neutral, edgecolor=gray, lw=.9,
    ))
    label(50, 60.25, "Baseline or\nhypotheses?", 9.4, True)
    for center, tip, color in [(25, 34, blue), (75, 66, orange)]:
        line([(tip, 60.25), (center, 60.25)], color)
        arrow(center, 60.25, center, 53, color)

    label(26, 63.5, "Baseline", 8.6, color=blue)
    label(74, 63.5, "Hypotheses", 8.6, color=orange)

    box(3, 42, 44, 11, "Greedy decoding",
        "Choose the most probable token at each step", blue, greedy_fill)
    box(53, 42, 44, 11, "Sampling",
        "Randomly draw the next token",
        orange, sample_fill)
    arrow(25, 42, 25, 39, blue)
    arrow(75, 42, 75, 39, orange)
    box(3, 33, 44, 6, "One baseline transcript", color=blue, fill=greedy_fill)
    box(53, 33, 44, 6, "Ten sampled transcripts", color=orange, fill=sample_fill)

    line([(25, 33), (25, 30), (50, 30)], blue)
    line([(75, 33), (75, 30), (50, 30)], orange)
    arrow(50, 30, 50, 27.5)
    box(10, 18, 80, 9.5, "Build correction dataset", "Hypotheses + target")
    arrow(50, 18, 50, 14.5)

    # Example from the saved correction dataset, record a1d67ebd_682893_683954_185.
    label(3, 16.2, "Example", 9.6, True, "left")
    frame(3, 1.2, 94, 13.3)
    line([(55, 2.7), (55, 13)], "#A8B7BF")
    label(6, 11.7, "Input (hypotheses)", 9.6, True, "left")
    label(58, 11.7, "Target (ground truth)", 9.6, True, "left")
    hypotheses = ["i see a board", "i see a boy", "i see a bird"]
    for index, (y, hypothesis) in enumerate(zip([8.7, 6.1, 3.5], hypotheses), start=1):
        label(6, y, f"{index}.  {hypothesis}", align="left")
    label(58, 8.7, "i see a boy", align="left")

    output = config["figure_dir"] / "figure_3_whisper_decoding.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(output, dpi=400)
    finally:
        plt.close(figure)
    print(f"Wrote {output}")
