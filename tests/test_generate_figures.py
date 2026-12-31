"""Check that publication figures use pooled scores and consistent sample counts."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import evaluate
from figures import (
    figure_4_wer_change_by_corpus as corpus_change,
    figure_6_wer_by_reference_length as reference_length,
    figure_7_unique_hypotheses_histogram as sample_histogram,
)


class FigureTests(unittest.TestCase):
    def test_unique_whisper_histogram_counts_raw_ten_sample_pools(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            nbest_path = root / "nbest.json"
            samples_path = root / "samples.json"
            nbest_path.write_text(json.dumps({"repeated": {}, "varied": {}}))
            samples_path.write_text(json.dumps({
                "repeated": {"sampled_texts": ["Hello!"] * 5 + ["hello"] * 5},
                "varied": {"sampled_texts": [f"word {number}" for number in range(10)]},
            }))
            config = {
                "nbest_path": nbest_path,
                "whisper_samples_path": samples_path,
                "asr_sample_pool_size": 10,
            }
            counts, status = sample_histogram.inspect_sample_pools(config)
            self.assertTrue(status["available"])
            self.assertEqual(counts, {1: 1, 10: 1})

            samples_path.write_text(json.dumps({"repeated": {"sampled_texts": ["hello"] * 10}}))
            counts, status = sample_histogram.inspect_sample_pools(config)
            self.assertFalse(counts)
            self.assertEqual(status["missing_raw_sample_pools"], 1)

    def test_pooled_scores_empty_buckets_and_wer_over_100(self):
        # The 3–5-word bucket has one error in eight words: 12.5%, not the
        # 16.7% obtained by averaging the two utterance-level WERs.
        systems = {
            "whisper_1best": [
                ("short", "hello", "hello extra extra"),
                ("three", "a b c", "a b wrong"),
                ("five", "a b c d e", "a b c d e"),
            ],
            "gensec_zero_shot": [
                ("short", "hello", "hello extra extra extra"),
                ("three", "a b c", "a b c"),
                ("five", "a b c d e", "a b c d e"),
            ],
        }
        metadata = {
            "short": {"corpus": "A", "child_id": "A::child"},
            "three": {"corpus": "B", "child_id": "B::child"},
            "five": {"corpus": "B", "child_id": "B::child"},
        }
        metrics = {
            **{name: evaluate.score(rows) for name, rows in systems.items()},
            "by_reference_length": evaluate.reference_length_metrics(systems),
            "by_corpus": evaluate.corpus_metrics(systems, metadata),
        }

        rows = reference_length.figure_rows(metrics)
        self.assertEqual([row["utterances"] for row in rows], [1, 2])
        self.assertEqual(rows[0]["corrected"], 300)
        self.assertEqual(rows[1]["whisper"], 12.5)

        corpora = corpus_change.corpus_rows(metrics)
        self.assertEqual([row["corpus"] for row in corpora], ["B", "A"])
        self.assertEqual(corpora[0]["children"], 1)
        self.assertEqual(corpora[0]["utterances"], 2)
        self.assertEqual(corpora[0]["reduction"], 12.5)
        self.assertEqual(corpora[1]["reduction"], -100)


if __name__ == "__main__":
    unittest.main()
