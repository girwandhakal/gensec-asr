"""Offline regression tests for scripts/error_analysis/."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from config import error_analysis_settings
from error_analysis import (
    POS_TO_CLASS,
    broad_class,
    build_analysis,
    collapsed_class,
    extract_utterance_errors,
    length_bucket,
    verify_reconciliation,
    write_error_analysis,
)
from evaluate import count_errors
from text import normalize_prediction_for_scoring


class StubTagger:
    """Deterministic offline POS tagger keyed by token string."""

    TAGS = {
        "i": "PRON",
        "he": "PRON",
        "it": "PRON",
        "a": "DET",
        "the": "DET",
        "in": "ADP",
        "and": "CCONJ",
        "because": "SCONJ",
        "is": "AUX",
        "don't": "AUX",
        "it's": "PRON",
        "to": "PART",
        "not": "PART",
        "love": "VERB",
        "loved": "VERB",
        "want": "VERB",
        "red": "ADJ",
        "blue": "ADJ",
        "ball": "NOUN",
        "river": "NOUN",
        "zoo": "NOUN",
        "two": "NUM",
        "um": "INTJ",
        "mm": "INTJ",
        "yeah": "INTJ",
        "big": "ADJ",
        "quickly": "ADV",
    }

    def metadata(self) -> dict[str, str]:
        return {
            "backend": "spacy",
            "model": "stub_en_core_web_sm",
            "model_version": "0.0.0",
            "spacy_version": "3.0.0",
        }

    def tag_batch(self, token_sequences):
        return [
            [(tok, pos := self.TAGS.get(tok, "X"), broad_class(pos)) for tok in seq]
            for seq in token_sequences
        ]


def test_pos_mapping_and_collapsed_classes():
    for tag, expected in (
        ("NOUN", "content"),
        ("PROPN", "content"),
        ("VERB", "content"),
        ("ADJ", "content"),
        ("ADV", "content"),
        ("NUM", "content"),
        ("DET", "function"),
        ("PRON", "function"),
        ("ADP", "function"),
        ("CCONJ", "function"),
        ("SCONJ", "function"),
        ("AUX", "function"),
        ("PART", "function"),
        ("INTJ", "discourse_filler"),
        ("X", "other"),
        ("UNKNOWN_TAG", "other"),
    ):
        assert broad_class(tag) == expected
    assert "NOUN" in POS_TO_CLASS
    assert collapsed_class("content") == "content"
    assert collapsed_class("function") == "function_or_filler"
    assert collapsed_class("discourse_filler") == "function_or_filler"
    assert collapsed_class("other") == "other"


def test_length_buckets():
    assert length_bucket(1) == "1 word"
    assert length_bucket(2) == "2 words"
    assert length_bucket(3) == "3-5 words"
    assert length_bucket(5) == "3-5 words"
    assert length_bucket(6) == "6-10 words"
    assert length_bucket(10) == "6-10 words"
    assert length_bucket(11) == "11+ words"


def test_extract_attribution_contractions_and_reconciliation():
    rows = [
        {
            "id": "u2",
            "truth": "i want the red ball",
            "one_best": "i want the blue ball",
            "prediction": "i want the big red ball",
        },
        {
            "id": "u1",
            "truth": "it's in a river",
            "one_best": "it's a river",
            "prediction": "mm it's in a river",
        },
        {
            "id": "u3",
            "truth": "don't love zoo",
            "one_best": "don't love",
            "prediction": "don't loved zoo",
        },
    ]
    metadata = {
        "u1": {"corpus": "ENNI", "group": "LT"},
        "u2": {"corpus": "OCSC", "group": "TD"},
        "u3": {"corpus": "ENNI", "group": "TD"},
    }
    systems = {"whisper_1best": "one_best", "gensec_zero_shot": "prediction"}
    records, ref_totals = extract_utterance_errors(rows, metadata, systems, StubTagger())

    assert ref_totals == {"whisper_1best": 12, "gensec_zero_shot": 12}

    # Build expected metrics directly from evaluate.count_errors()
    metrics = {}
    for sys_name, col in systems.items():
        s_sum = d_sum = i_sum = w_sum = 0
        for row in rows:
            ref = row["truth"].split()
            hyp = normalize_prediction_for_scoring(row[col]).split()
            s, d, ins = count_errors(ref, hyp)
            s_sum += s
            d_sum += d
            i_sum += ins
            w_sum += len(ref)
        metrics[sys_name] = {
            "utterances": len(rows),
            "reference_words": w_sum,
            "substitutions": s_sum,
            "deletions": d_sum,
            "insertions": i_sum,
        }

    reconciled = verify_reconciliation(records, metrics)
    assert reconciled["whisper_1best"] == {
        "utterances": 3,
        "ref_words": 12,
        "S": 1,
        "D": 2,
        "I": 0,
    }
    assert reconciled["gensec_zero_shot"] == {
        "utterances": 3,
        "ref_words": 12,
        "S": 1,
        "D": 0,
        "I": 2,
    }

    # Attribution check: S/D use reference word, I uses hypothesis word
    by_uid = {(r.system, r.uid): r for r in records}
    sub_event = by_uid[("whisper_1best", "u2")].errors[0]
    assert sub_event.error_type == "S"
    assert sub_event.ref_token == "red"
    assert sub_event.hyp_token == "blue"
    assert sub_event.attributed_class == "content"

    ins_event = by_uid[("gensec_zero_shot", "u1")].errors[0]
    assert ins_event.error_type == "I"
    assert ins_event.hyp_token == "mm"
    assert ins_event.attributed_pos == "INTJ"
    assert ins_event.attributed_class == "discourse_filler"

    # Mismatched counts must fail loudly
    bad_metrics = {
        **metrics,
        "whisper_1best": {**metrics["whisper_1best"], "substitutions": 999},
    }
    with pytest.raises(ValueError, match="substitutions count mismatch"):
        verify_reconciliation(records, bad_metrics)


def test_build_and_write_artifacts(tmp_path: Path):
    rows = [
        {
            "id": "u1",
            "truth": "i want the red ball",
            "one_best": "i want the blue ball",
            "prediction": "i want the big red ball",
        },
        {
            "id": "u2",
            "truth": "in a river",
            "one_best": "a river",
            "prediction": "mm in a river",
        },
    ]
    metadata = {
        "u1": {"corpus": "ENNI", "group": "LT"},
        "u2": {"corpus": "OCSC", "group": "TD"},
    }
    systems = {"whisper_1best": "one_best", "gensec_zero_shot": "prediction"}
    tagger = StubTagger()
    records, _ = extract_utterance_errors(rows, metadata, systems, tagger)
    metrics = {
        "whisper_1best": {
            "utterances": 2,
            "reference_words": 8,
            "substitutions": 1,
            "deletions": 1,
            "insertions": 0,
        },
        "gensec_zero_shot": {
            "utterances": 2,
            "reference_words": 8,
            "substitutions": 0,
            "deletions": 0,
            "insertions": 2,
        },
    }
    reconciled = verify_reconciliation(records, metrics)
    settings = error_analysis_settings({})
    analysis = build_analysis(
        records,
        settings,
        reconciled,
        {**tagger.metadata(), "predictions_sha256": "abc", "totals_sha256": "def"},
    )
    # Filler exclusion drops `mm` insertion from examples
    for ex in analysis["examples"]:
        assert ex["hyp_token"] != "mm"
        assert ex["ref_token"] != "mm"

    text = write_error_analysis(tmp_path, analysis)
    assert "Reconciliation: PASSED" in text
    expected_files = (
        "error_analysis_metrics.json",
        "error_pos_summary.csv",
        "error_pos_by_group.csv",
        "error_pos_by_corpus.csv",
        "error_pos_by_length.csv",
        "error_substitution_confusions.csv",
        "error_top_lexical.csv",
        "error_examples.csv",
        "error_analysis_report.txt",
    )
    for name in expected_files:
        assert (tmp_path / name).is_file(), f"Missing {name}"

    loaded = json.loads((tmp_path / "error_analysis_metrics.json").read_text(encoding="utf-8"))
    assert loaded["reconciliation"]["whisper_1best"]["S"] == 1
    with (tmp_path / "error_pos_summary.csv").open(encoding="utf-8") as handle:
        summary_rows = list(csv.DictReader(handle))
    assert any(r["level"] == "broad" and r["category"] == "content" for r in summary_rows)


def test_error_analysis_settings_validation():
    defaults = error_analysis_settings({})
    assert defaults["enabled"] is True
    assert defaults["spacy_model"] == "en_core_web_sm"
    with pytest.raises(ValueError, match="Unsupported error_analysis.backend"):
        error_analysis_settings({"error_analysis": {"backend": "nltk"}})
    with pytest.raises(ValueError, match="example_min_words cannot exceed"):
        error_analysis_settings(
            {"error_analysis": {"example_min_words": 8, "example_max_words": 3}}
        )
