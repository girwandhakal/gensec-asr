"""Reproduce the manuscript's upstream dataset selection snapshot."""

from .selection_flow import save_selection_flow

# Recorded in the existing manuscript figure. The current upstream stage
# summary does not report the counts for all of these historical steps.
INITIAL_UTTERANCES = 156_358
STEPS = (
    ("Minimum\nduration", "Audio < 0.5 s", 18_992),
    ("Speech\nrate", "Rate > 4\nwords/s", 16_235),
    ("Adult\noverlap", "Overlap\n≥ 100 ms", 6_766),
    ("Longitudinal\nutterance\ncap", "", 0),
    ("MLU\nbalancing", "MLU\nbalancing", 39_834),
    ("Maximum\nduration", "Audio > 30 s", 48),
)


def render(config: dict) -> None:
    output = config["figure_dir"] / "figure_2_dataset_selection_flow.png"
    save_selection_flow(
        "Timestamped\nutterances", INITIAL_UTTERANCES, STEPS, output,
        font_scale=2.2, figsize=(13.2, 5.4), percentage_separator="\n",
    )
    print(f"Wrote {output} (manuscript snapshot)")
