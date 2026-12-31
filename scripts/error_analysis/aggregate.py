"""Aggregate POS-tagged error events into manuscript-ready summary tables."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping

from .classify import STANDARD_FILLERS, collapsed_class
from .examples import select_examples
from .extract import UtteranceRecord

BROAD_ORDER = ("content", "function", "discourse_filler", "other")
ERROR_ORDER = ("S", "D", "I")


def _summarize_slice(
    records: Iterable[UtteranceRecord], extra_key_fn=None, extra_name: str | None = None
) -> list[dict[str, object]]:
    """Aggregate broad, collapsed, and UD POS counts, optionally grouped by one extra key."""
    if (extra_key_fn is None) != (extra_name is None):
        raise ValueError("extra_key_fn and extra_name must be supplied together")
    ref_words: Counter = Counter()
    error_totals: Counter = Counter()
    counts_broad: Counter = Counter()
    counts_collapsed: Counter = Counter()
    counts_pos: Counter = Counter()

    for rec in records:
        extra = extra_key_fn(rec) if extra_key_fn else None
        base = (rec.system,) if extra_name is None else (rec.system, extra)
        ref_words[base] += rec.ref_words
        for err in rec.errors:
            error_totals[(*base, err.error_type)] += 1
            counts_broad[(*base, err.error_type, err.attributed_class)] += 1
            counts_collapsed[(*base, err.error_type, collapsed_class(err.attributed_class))] += 1
            counts_pos[(*base, err.error_type, err.attributed_pos)] += 1

    rows: list[dict[str, object]] = []
    for level, counter in (
        ("broad", counts_broad),
        ("collapsed", counts_collapsed),
        ("pos", counts_pos),
    ):
        for key, count in sorted(counter.items()):
            if extra_name is None:
                system, err_type, category = key
                base = (system,)
            else:
                system, extra, err_type, category = key
                base = (system, extra)
            tot_err = error_totals[(*base, err_type)]
            tot_ref = ref_words[base]
            row: dict[str, object] = {"system": system}
            if extra_name is not None:
                row[extra_name] = extra
            row.update(
                error_type=err_type,
                level=level,
                category=category,
                count=count,
                pct_of_error_type=round(count / tot_err * 100, 4) if tot_err else 0.0,
                pct_of_ref_words=round(count / tot_ref * 100, 4) if tot_ref else 0.0,
                ref_words=tot_ref,
                total_errors=tot_err,
            )
            rows.append(row)
    return rows


def _substitution_confusions(
    records: Iterable[UtteranceRecord], top_k: int
) -> list[dict[str, object]]:
    """Count the top_k (ref_pos, hyp_pos) substitution pairs per system."""
    by_system: dict[str, Counter] = defaultdict(Counter)
    totals: Counter = Counter()
    for rec in records:
        for err in rec.errors:
            if err.error_type != "S":
                continue
            totals[rec.system] += 1
            by_system[rec.system][(err.ref_pos, err.hyp_pos, err.ref_class, err.hyp_class)] += 1

    rows: list[dict[str, object]] = []
    for system, counter in sorted(by_system.items()):
        total = totals[system]
        for (rpos, hpos, rcls, hcls), count in counter.most_common(top_k):
            rows.append(
                {
                    "system": system,
                    "ref_pos": rpos,
                    "hyp_pos": hpos,
                    "ref_class": rcls,
                    "hyp_class": hcls,
                    "count": count,
                    "pct_of_substitutions": round(count / total * 100, 4) if total else 0.0,
                }
            )
    return rows


def _top_lexical(records: Iterable[UtteranceRecord], top_k: int) -> list[dict[str, object]]:
    """Count the top_k lexical error items per (system, error_type, broad_class)."""
    buckets: dict[tuple[str, str, str], Counter] = defaultdict(Counter)
    for rec in records:
        for err in rec.errors:
            key = (rec.system, err.error_type, err.attributed_class)
            buckets[key][(err.attributed_pos, err.ref_token, err.hyp_token)] += 1

    rows: list[dict[str, object]] = []
    for (system, err_type, bcls), counter in sorted(buckets.items()):
        for (pos, rt, ht), count in counter.most_common(top_k):
            rows.append(
                {
                    "system": system,
                    "error_type": err_type,
                    "broad_class": bcls,
                    "pos": pos,
                    "ref_token": rt,
                    "hyp_token": ht,
                    "count": count,
                }
            )
    return rows


def _diagnostics(records: Iterable[UtteranceRecord]) -> dict[str, object]:
    """Summarize contraction tags, filler tagging consistency, and other-class share."""
    contraction_tags: dict[str, Counter] = defaultdict(Counter)
    filler_tags: dict[str, Counter] = defaultdict(Counter)
    other_error_counts: Counter = Counter()
    total_error_counts: Counter = Counter()

    for rec in records:
        for err in rec.errors:
            total_error_counts[rec.system] += 1
            if err.attributed_class == "other":
                other_error_counts[rec.system] += 1
            token = err.hyp_token if err.error_type == "I" else err.ref_token
            pos = err.attributed_pos
            if "'" in token:
                contraction_tags[token][pos] += 1
            if token in STANDARD_FILLERS:
                filler_tags[token][pos] += 1

    top_contractions = sorted(
        contraction_tags.items(), key=lambda kv: sum(kv[1].values()), reverse=True
    )[:15]
    filler_summary = {}
    filler_warnings = []
    for filler, counter in sorted(filler_tags.items()):
        total = sum(counter.values())
        intj = counter.get("INTJ", 0)
        non_intj_rate = (total - intj) / total if total else 0.0
        filler_summary[filler] = {"total": total, "tags": dict(counter.most_common())}
        if total >= 10 and non_intj_rate > 0.10:
            filler_warnings.append(
                f"{filler!r}: {non_intj_rate:.1%} of {total} error tokens tagged non-INTJ"
            )

    return {
        "top_contractions": {
            tok: {"total": sum(c.values()), "tags": dict(c.most_common())}
            for tok, c in top_contractions
        },
        "fillers": filler_summary,
        "filler_warnings": filler_warnings,
        "other_class_share": {
            sys: round(other_error_counts[sys] / total_error_counts[sys] * 100, 3)
            if total_error_counts[sys]
            else 0.0
            for sys in sorted(total_error_counts)
        },
    }


def build_analysis(
    records: list[UtteranceRecord],
    settings: Mapping[str, object],
    reconciliation: Mapping[str, Mapping[str, int]],
    provenance: Mapping[str, object],
) -> dict[str, object]:
    """Assemble all aggregated tables, examples, diagnostics, and provenance."""
    top_k_lex = int(settings["top_k_lexical"])
    top_k_conf = int(settings["top_k_confusions"])
    return {
        "provenance": dict(provenance),
        "reconciliation": dict(reconciliation),
        "summary": _summarize_slice(records),
        "by_group": _summarize_slice(records, lambda r: r.group, "group"),
        "by_corpus": _summarize_slice(records, lambda r: r.corpus, "corpus"),
        "by_length": _summarize_slice(records, lambda r: r.length_bucket, "length_bucket"),
        "substitution_confusions": _substitution_confusions(records, top_k_conf),
        "top_lexical": _top_lexical(records, top_k_lex),
        "examples": select_examples(
            records,
            per_category=int(settings["examples_per_category"]),
            min_words=int(settings["example_min_words"]),
            max_words=int(settings["example_max_words"]),
            exclude_fillers=bool(settings["exclude_fillers_in_examples"]),
        ),
        "diagnostics": _diagnostics(records),
    }
