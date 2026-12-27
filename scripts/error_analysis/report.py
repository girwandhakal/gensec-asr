"""Write linguistic error-analysis CSV, JSON, and human-readable text reports."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from .aggregate import BROAD_ORDER, ERROR_ORDER

ERROR_LABELS = {"S": "Substitutions", "D": "Deletions", "I": "Insertions"}


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]], columns: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})


def format_report(analysis: Mapping[str, object]) -> str:
    """Format a concise text report ready for manuscript cross-checking."""
    prov = analysis["provenance"]
    rec = analysis["reconciliation"]
    summary = analysis["summary"]
    lines = [
        "Linguistic Error-Type Analysis",
        "=" * 72,
        f"Tagger: {prov.get('backend')} / {prov.get('model')} "
        f"(v{prov.get('model_version')}, spaCy v{prov.get('spacy_version')})",
        f"Predictions SHA-256: {prov.get('predictions_sha256', 'unknown')}",
        f"Totals SHA-256: {prov.get('totals_sha256', 'unknown')}",
        "Reconciliation: PASSED",
        "",
    ]

    for system, counts in sorted(rec.items()):
        lines.append(
            f"  {system}: {counts['utterances']:,} utts, {counts['ref_words']:,} ref words, "
            f"S={counts['S']:,}, D={counts['D']:,}, I={counts['I']:,}"
        )

    lines.append("")
    lines.append("Broad Error Breakdown (content / function / discourse_filler / other)")
    lines.append("-" * 72)
    index = {
        (r["system"], r["error_type"], r["category"]): r
        for r in summary
        if r["level"] == "broad"
    }
    for system in sorted(rec):
        lines.append(f"\n[{system}]")
        for err_type in ERROR_ORDER:
            total = rec[system][err_type]
            parts = []
            for cat in BROAD_ORDER:
                row = index.get((system, err_type, cat))
                count = int(row["count"]) if row else 0
                pct = float(row["pct_of_error_type"]) if row else 0.0
                if count or cat != "other":
                    parts.append(f"{cat}={count:,} ({pct:.1f}%)")
            lines.append(f"  {ERROR_LABELS[err_type]:<14} ({total:>6,}): " + ", ".join(parts))

    diag = analysis["diagnostics"]
    lines.append("")
    lines.append("Diagnostics")
    lines.append("-" * 72)
    for sys, share in sorted(diag["other_class_share"].items()):
        lines.append(f"  other-class share ({sys}): {share:.2f}% of error tokens")
    if diag["filler_warnings"]:
        lines.append("  Filler tagging warnings:")
        for warning in diag["filler_warnings"]:
            lines.append(f"    - {warning}")
    else:
        lines.append("  Filler tagging warnings: none")

    if diag["top_contractions"]:
        lines.append("  Top contractions (error tokens):")
        for tok, info in list(diag["top_contractions"].items())[:10]:
            tags = ", ".join(f"{t}:{n}" for t, n in info["tags"].items())
            lines.append(f"    {tok:<12} ({info['total']:>4}): {tags}")

    return "\n".join(lines) + "\n"


def write_error_analysis(output_dir: Path, analysis: Mapping[str, object]) -> str:
    """Write all CSV, JSON, and text artifacts under `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    base_cols = (
        "system",
        "error_type",
        "level",
        "category",
        "count",
        "pct_of_error_type",
        "pct_of_ref_words",
        "ref_words",
        "total_errors",
    )
    _write_csv(output_dir / "error_pos_summary.csv", analysis["summary"], base_cols)
    _write_csv(
        output_dir / "error_pos_by_group.csv",
        analysis["by_group"],
        ("system", "group", *base_cols[1:]),
    )
    _write_csv(
        output_dir / "error_pos_by_corpus.csv",
        analysis["by_corpus"],
        ("system", "corpus", *base_cols[1:]),
    )
    _write_csv(
        output_dir / "error_pos_by_length.csv",
        analysis["by_length"],
        ("system", "length_bucket", *base_cols[1:]),
    )
    _write_csv(
        output_dir / "error_substitution_confusions.csv",
        analysis["substitution_confusions"],
        ("system", "ref_pos", "hyp_pos", "ref_class", "hyp_class", "count", "pct_of_substitutions"),
    )
    _write_csv(
        output_dir / "error_top_lexical.csv",
        analysis["top_lexical"],
        ("system", "error_type", "broad_class", "pos", "ref_token", "hyp_token", "count"),
    )
    _write_csv(
        output_dir / "error_examples.csv",
        analysis["examples"],
        (
            "system",
            "uid",
            "corpus",
            "group",
            "error_type",
            "broad_class",
            "pos",
            "ref_token",
            "hyp_token",
            "reference",
            "hypothesis",
        ),
    )
    (output_dir / "error_analysis_metrics.json").write_text(
        json.dumps(analysis, indent=2), encoding="utf-8"
    )
    text = format_report(analysis)
    (output_dir / "error_analysis_report.txt").write_text(text, encoding="utf-8")
    return text
