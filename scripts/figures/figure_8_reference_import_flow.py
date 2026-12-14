"""Render the reference import flow from the current run's audit counts."""

import json

from .selection_flow import save_selection_flow


def render(config: dict) -> None:
    reference_map = config.get("reference_map_path")
    data_dir = reference_map.parent if reference_map else config.get("data_dir")
    audit_path = data_dir / "reference_import_counts.json" if data_dir else None
    if audit_path is None or not audit_path.is_file():
        print("Skipping reference import flow: reference_import_counts.json is unavailable")
        return

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    excluded = audit["excluded"]
    steps = [
        ("Reference text", "Empty reference", ("empty_cleaned_reference",)),
        ("Audio path", "No audio path", ("no_audio_path",)),
        ("Clip interval", "Invalid interval", ("unparseable_clip_interval",)),
        ("Minimum duration", "Short clip", ("point_bullet_timestamp", "clip_too_short")),
        ("Speech rate", "High speech rate", ("impossible_speech_rate",)),
    ]
    initial = audit["retained"] + sum(excluded.values())
    counts = [(stage, reason, sum(excluded.get(key, 0) for key in keys))
              for stage, reason, keys in steps]
    if initial - sum(removed for _, _, removed in counts) != audit["retained"]:
        raise ValueError("Reference import counts contain an unrecognized exclusion reason")

    output = config["figure_dir"] / "figure_8_reference_import_flow.png"
    save_selection_flow("Media report\nrows", initial, counts, output)
    print(f"Wrote {output}")
