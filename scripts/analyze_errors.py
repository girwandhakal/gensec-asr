"""Inspect common substitutions, deletions and insertions in saved GenSEC predictions."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import load_config, predictions_path
from evaluate import align
from reference_io import read_prediction_rows
from run_analysis import run_linguistic_error_analysis
from text import normalize_prediction_for_scoring

TOP = 25


def tally(pairs) -> tuple[Counter, Counter, Counter]:
    """Substituted pairs, deleted words and inserted words across every utterance."""
    substitutions: Counter = Counter()
    deletions: Counter = Counter()
    insertions: Counter = Counter()

    for reference_text, hypothesis_text in pairs:
        reference = reference_text.split()
        hypothesis = normalize_prediction_for_scoring(hypothesis_text).split()

        # align() walks backwards, so track both cursors to recover the words.
        i, j = len(reference), len(hypothesis)
        for operation, _ in align(reference, hypothesis):
            if operation in ("M", "S"):
                if operation == "S":
                    substitutions[(reference[i - 1], hypothesis[j - 1])] += 1
                i, j = i - 1, j - 1
            elif operation == "D":
                deletions[reference[i - 1]] += 1
                i -= 1
            else:
                insertions[hypothesis[j - 1]] += 1
                j -= 1

    return substitutions, deletions, insertions


def concentration(counter: Counter) -> str:
    """Summarize how often the most frequent error types occur."""
    total = sum(counter.values())
    if not total:
        return "nothing to report"

    head = sum(count for _, count in counter.most_common(TOP))
    return (
        f"{total:,} across {len(counter):,} distinct types; "
        f"the top {TOP} cover {head / total:.1%}"
    )


def main(config: dict | None = None, *, linguistic: bool = False) -> None:
    config = config or load_config()

    source = predictions_path(config)
    if not source.is_file():
        raise SystemExit(f"Missing predictions: {source}")

    if linguistic:
        metrics_path = config["results_dir"] / "metrics.json"
        if not metrics_path.is_file():
            raise SystemExit(f"Missing Stage 5 metrics: {metrics_path}")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        output_dir = config["results_dir"] / "analysis" / "error_analysis"
        print(run_linguistic_error_analysis(config, source, metrics, output_dir))
        return

    rows = read_prediction_rows(source)
    print(f"Utterances: {len(rows):,}\n")

    substitutions, deletions, insertions = tally(
        (row["truth"], row["prediction"]) for row in rows
    )

    print(f"SUBSTITUTIONS  {concentration(substitutions)}")
    print("-" * 60)
    for (reference, hypothesis), count in substitutions.most_common(TOP):
        print(f"  {count:>6}  {reference!r:>18} -> {hypothesis!r}")

    for name, counter in (("DELETIONS", deletions), ("INSERTIONS", insertions)):
        print(f"\n{name}  {concentration(counter)}")
        print("-" * 60)
        for word, count in counter.most_common(TOP):
            print(f"  {count:>6}  {word!r}")

    endings = Counter()
    for row in rows:
        words = row["prediction"].split()
        if words and words[-1].endswith("'"):
            endings[words[-1]] += 1
    count = endings.total()
    rate = f" ({count / len(rows):.2%})" if rows else ""
    print(f"\nPOSSIBLE MID-WORD TRUNCATIONS  {count:,} of {len(rows):,}{rate}")
    for word, count in endings.most_common(5):
        print(f"  {count:>6}  {word!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--linguistic",
        action="store_true",
        help="Run spaCy POS-tagged linguistic error analysis and reconcile with metrics.json.",
    )
    args = parser.parse_args()
    main(linguistic=args.linguistic)
