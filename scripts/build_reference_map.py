"""Import finalized ground truth from the upstream media report without cleaning it."""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audio_filter import audio_filter
from config import load_config
from io_utils import atomic_write_json

REQUIRED_COLUMNS = {
    "utterance_id", "utterance", "audio_path", "raw_utterance",
    "corpus", "group", "child_id",
}


def build_reference_map(config: dict) -> tuple[dict[str, str], dict[str, dict]]:
    """Validate finalized audio/reference pairs and write alignment audit counts."""
    report_path = config["reference_report_csv"]
    media_dir = config["media_dir"].resolve()
    csv.field_size_limit(10_000_000)
    references, metadata = {}, {}
    exclusions = Counter()
    alignment_audit = Counter()
    alignment_drops = {}
    seen = set()
    directories = {}
    with report_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Media report is not finalized (missing {sorted(missing)}). "
                             "Run asr-dataset-pipelines/src/media_pipeline/ground_truth.py first.")
        for line, row in enumerate(reader, 2):
            if not row["utterance"].strip():
                exclusions["empty_cleaned_reference"] += 1
                continue
            if not row["audio_path"]:
                exclusions["no_audio_path"] += 1
                continue
            uid, reference = row["utterance_id"], row["utterance"]
            if not uid or uid in seen:
                raise ValueError(f"Missing or duplicate utterance ID on report row {line}: {uid}")
            seen.add(uid)
            relative = Path(row["audio_path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Audio path escapes media directory on report row {line}")
            if relative.parent not in directories:
                parent = (media_dir / relative.parent).resolve()
                if not parent.is_relative_to(media_dir):
                    raise ValueError(f"Audio path escapes media directory on report row {line}")
                # Cache per-directory listings (ignoring symlinks) instead of stat-ing per row.
                files = {}
                if parent.is_dir():
                    with os.scandir(parent) as entries:
                        files = {entry.name: entry.stat().st_size for entry in entries
                                 if entry.is_file(follow_symlinks=False)}
                directories[relative.parent] = files
            if relative.stem != uid or not directories[relative.parent].get(relative.name, 0):
                raise ValueError(f"Missing audio or ID/path mismatch on report row {line}: {relative}")
            issue = audio_filter(uid, reference, config)
            if issue:
                exclusions[issue] += 1
                alignment_audit[(row["group"], row["corpus"], issue)] += 1
                alignment_drops[uid] = {"reason": issue, "group": row["group"],
                                        "corpus": row["corpus"]}
                continue
            # Ground truth is copied exactly as a string, never normalized here.
            references[uid] = reference
            metadata[uid] = {key: row[key] for key in ("corpus", "group", "child_id", "audio_path")}
    if not references:
        raise ValueError("No ready audio/reference pairs in the finalized media report")
    print(f"Finalized reference/audio pairs: {len(references):,}")
    print(f"Upstream exclusions: {dict(exclusions)}")
    if "data_dir" in config:
        audit_path = config["data_dir"] / "reference_alignment_exclusions.json"
        atomic_write_json(audit_path, [
            {"group": group, "corpus": corpus, "reason": reason, "count": count}
            for (group, corpus, reason), count in sorted(alignment_audit.items())
        ])
        atomic_write_json(config["data_dir"] / "reference_alignment_drops.json", alignment_drops)
        atomic_write_json(
            config["data_dir"] / "reference_import_counts.json",
            {"retained": len(references), "excluded": dict(exclusions)},
        )
        print(f"Wrote {audit_path}")
    return references, metadata


def main(config: dict | None = None) -> None:
    if config is None:
        config = load_config()
    references, metadata = build_reference_map(config)
    atomic_write_json(config["reference_map_path"], references)
    atomic_write_json(config["metadata_path"], metadata)


if __name__ == "__main__":
    main()
