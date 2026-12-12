"""Check that publication figures use pooled scores and consistent sample counts."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import evaluate
import generate_figures
from figures import (
    figure_4_wer_by_reference_length as reference_length,
    figure_5_word_errors_by_type as error_types,
    figure_6_wer_change_by_corpus as corpus_change,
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

    def test_partial_sample_cache_skips_only_histogram(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            figure_dir = root / "figure"
            figure_dir.mkdir()
            (root / "metrics.json").write_text(json.dumps(self.metrics()), encoding="utf-8")
            (root / "nbest.json").write_text(json.dumps({"one": {}, "two": {}}), encoding="utf-8")
            (root / "samples.json").write_text(json.dumps({
                "one": {"sampled_texts": ["hello"] * 10}
            }), encoding="utf-8")
            stale_histogram = figure_dir / "figure_7_unique_hypotheses_histogram.png"
            stale_counts = figure_dir / "unique_hypotheses_counts.json"
            stale_histogram.write_bytes(b"old")
            stale_counts.write_text("{}", encoding="utf-8")
            config = dict(results_dir=root, figure_dir=figure_dir,
                          inference_modes=["zero_shot"], nbest_path=root / "nbest.json",
                          whisper_samples_path=root / "samples.json", asr_sample_pool_size=10)
            with (
                patch.object(reference_length, "save_reference_length_figure") as reference,
                patch.object(error_types, "save_error_type_figure") as errors,
                patch.object(corpus_change, "save_corpus_figure") as corpus,
                patch.object(sample_histogram, "save_unique_sample_histogram") as histogram,
            ):
                generate_figures.main(config)
            reference.assert_called_once()
            errors.assert_called_once()
            corpus.assert_called_once()
            histogram.assert_not_called()
            self.assertFalse(stale_histogram.exists())
            self.assertFalse(stale_counts.exists())
            status = json.loads((figure_dir / "unique_hypotheses_status.json").read_text(encoding="utf-8"))
            self.assertFalse(status["available"])
            self.assertEqual(status["missing_raw_sample_pools"], 1)

    def metrics(self):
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
        return {
            **{name: evaluate.score(rows) for name, rows in systems.items()},
            "by_reference_length": evaluate.reference_length_metrics(systems),
            "by_corpus": evaluate.corpus_metrics(systems, metadata),
        }

    def test_pooled_scores_empty_buckets_and_wer_over_100(self):
        rows = reference_length.figure_rows(self.metrics(), "zero_shot")
        self.assertEqual([row["utterances"] for row in rows], [1, 2])
        self.assertEqual(rows[0]["corrected"], 300)
        self.assertEqual(rows[1]["whisper"], 12.5)

        corpora = corpus_change.corpus_rows(self.metrics(), "zero_shot")
        self.assertEqual([row["corpus"] for row in corpora], ["B", "A"])
        self.assertEqual(corpora[0]["children"], 1)
        self.assertEqual(corpora[0]["utterances"], 2)
        self.assertEqual(corpora[0]["reduction"], 12.5)
        self.assertEqual(corpora[1]["reduction"], -100)

    def test_mismatched_denominators_are_rejected(self):
        metrics = self.metrics()
        metrics["by_reference_length"][0]["systems"]["gensec_zero_shot"]["reference_words"] += 1
        with self.assertRaisesRegex(ValueError, "different reference counts"):
            reference_length.figure_rows(metrics, "zero_shot")

        metrics = self.metrics()
        metrics["gensec_zero_shot"]["reference_words"] += 1
        with self.assertRaisesRegex(ValueError, "different reference counts"):
            error_types.error_type_rows(metrics, "zero_shot")

        metrics = self.metrics()
        metrics["gensec_zero_shot"]["insertions"] += 1
        with self.assertRaisesRegex(ValueError, "do not sum"):
            error_types.error_type_rows(metrics, "zero_shot")

    def test_missing_or_incomplete_metrics_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "rerun scripts/evaluate.py"):
            reference_length.figure_rows({}, "zero_shot")

        metrics = self.metrics()
        metrics["whisper_1best"]["utterances"] += 1
        with self.assertRaisesRegex(ValueError, "do not cover all"):
            reference_length.figure_rows(metrics, "zero_shot")

        with self.assertRaisesRegex(ValueError, "Corpus counts do not cover"):
            corpus_change.corpus_rows(metrics, "zero_shot")

    def test_runner_renders_all_figures_and_writes_sample_reports(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "metrics.json").write_text(json.dumps(self.metrics()), encoding="utf-8")
            (root / "nbest.json").write_text('{"one": {}}', encoding="utf-8")
            (root / "samples.json").write_text(json.dumps({
                "one": {"sampled_texts": ["hello"] * 10}
            }), encoding="utf-8")
            (root / "reference_import_counts.json").write_text(json.dumps({
                "retained": 3, "excluded": {"empty_cleaned_reference": 1}
            }), encoding="utf-8")
            config = {
                "data_dir": root,
                "results_dir": root,
                "figure_dir": root / "figure",
                "inference_modes": ["zero_shot"],
                "nbest_path": root / "nbest.json",
                "whisper_samples_path": root / "samples.json",
                "asr_sample_pool_size": 10,
            }
            generate_figures.main(config)

            outputs = {
                "figure_1_pipeline_overview.png": ((2100, 2060), 400),
                "figure_2_dataset_selection_flow.png": ((3000, 1050), 300),
                "figure_3_whisper_decoding.png": ((2900, 2660), 400),
                "figure_4_wer_by_reference_length.png": ((4320, 2700), 600),
                "figure_5_word_errors_by_type.png": ((4320, 2040), 600),
                "figure_6_wer_change_by_corpus.png": ((4320, 2040), 600),
                "figure_7_unique_hypotheses_histogram.png": ((4320, 2700), 600),
                "figure_8_reference_import_flow.png": ((3000, 1050), 300),
            }
            figure_dir = config["figure_dir"]
            self.assertEqual({p.name for p in figure_dir.iterdir()},
                             set(outputs) | {"unique_hypotheses_status.json",
                                             "unique_hypotheses_counts.json"})
            for name, (dimensions, dpi) in outputs.items():
                with Image.open(figure_dir / name) as image:
                    self.assertEqual(image.size, dimensions, name)
                    self.assertAlmostEqual(image.info["dpi"][0], dpi, places=1)
            counts = json.loads((figure_dir / "unique_hypotheses_counts.json").read_text())
            status = json.loads((figure_dir / "unique_hypotheses_status.json").read_text())
            self.assertEqual(counts["counts"]["1"], 1)
            self.assertTrue(status["available"])


if __name__ == "__main__":
    unittest.main()
