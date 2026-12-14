"""Render the manuscript pipeline overview as a black-and-white PNG."""


def render(config: dict) -> None:
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle

    steps = [
        "Acquire CHILDES data from TalkBank",
        "Clean utterances and prepare audio clips",
        f"Transcribe audio with {config.get('asr_display_name', 'Whisper')}",
        "Build the correction dataset",
        "Create training, validation, and test splits",
        "Fine-tune the LLM",
        "Test on held-out transcripts",
    ]
    figure = plt.figure(figsize=(5.25, 5.15), facecolor="white")
    axes = figure.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(-0.5, 6.5))
    axes.axis("off")
    for y, step in zip(reversed(range(len(steps))), steps):
        axes.add_patch(Rectangle(
            (0.065, y - 0.29), 0.87, 0.58,
            facecolor="white", edgecolor="black", linewidth=1.1,
        ))
        axes.text(0.5, y, step, ha="center", va="center", color="black", fontsize=11)
        if y:
            axes.annotate(
                "", xy=(0.5, y - 0.71), xytext=(0.5, y - 0.29),
                arrowprops={
                    "arrowstyle": "-|>", "color": "black", "lw": 1.1,
                    "shrinkA": 0, "shrinkB": 0, "mutation_scale": 10,
                },
            )
    output = config["figure_dir"] / "figure_1_pipeline_overview.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(output, dpi=400)
    finally:
        plt.close(figure)
    print(f"Wrote {output}")
