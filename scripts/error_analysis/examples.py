"""Deterministic single-error example selector for linguistic error analysis."""

from __future__ import annotations

from collections.abc import Iterable

from .classify import STANDARD_FILLERS
from .extract import UtteranceRecord


def select_examples(
    records: Iterable[UtteranceRecord],
    *,
    per_category: int = 3,
    min_words: int = 3,
    max_words: int = 8,
    exclude_fillers: bool = True,
) -> list[dict[str, str]]:
    """Select deterministic single-error examples per (system, error_type, broad_class)."""
    ordered = sorted(records, key=lambda r: (r.system, r.uid))
    counts: dict[tuple[str, str, str], int] = {}
    selected: list[dict[str, str]] = []

    for rec in ordered:
        if not (min_words <= rec.ref_words <= max_words):
            continue
        if len(rec.errors) != 1:
            continue
        err = rec.errors[0]
        if exclude_fillers and (
            err.ref_token in STANDARD_FILLERS or err.hyp_token in STANDARD_FILLERS
        ):
            continue
        key = (rec.system, err.error_type, err.attributed_class)
        seen = counts.get(key, 0)
        if seen >= per_category:
            continue
        counts[key] = seen + 1
        selected.append(
            {
                "system": rec.system,
                "uid": rec.uid,
                "corpus": rec.corpus,
                "group": rec.group,
                "error_type": err.error_type,
                "broad_class": err.attributed_class,
                "pos": err.attributed_pos,
                "ref_token": err.ref_token,
                "hyp_token": err.hyp_token,
                "reference": rec.reference,
                "hypothesis": rec.hypothesis,
            }
        )
    return selected
