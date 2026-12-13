import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import evaluate, run_analysis
from scripts.config import analysis_settings, load_config


class IntegrationTests(unittest.TestCase):
    def test_legacy_config(self):
        self.assertEqual(analysis_settings({"bootstrap_iterations": 35})["bootstrap_iterations"], 35)
        with self.assertRaises(ValueError):
            analysis_settings({"analysis": {"bootstrap_iterations": 50}, "bootstrap_iterations": 35})

    def test_replay(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = load_config()
            cfg.update(
                predictions_dir=root,
                results_dir=root,
                metadata_path=root / "metadata.json",
                nbest_path=root / "nbest.json",
                config_path=root / "configs/test.yaml",
                update_results_document=True,
            )
            cfg["analysis"].update(bootstrap_iterations=100, permutation_iterations=20)
            rows, meta, nbest = ["id,truth,prediction"], {}, {}
            for child in range(9):
                for i in range(1 if child == 8 else 5):
                    uid = f"u{child}_{i}"
                    rows.append(f"{uid},hello," + ("hello" if i < child % 5 else ""))
                    meta[uid] = {
                        "child_id": f"{child:03}",
                        "group": "LT" if child % 2 else "TD",
                        "corpus": "X",
                    }
                    nbest[uid] = {"1best_text": "oops"}
            cfg["metadata_path"].write_text(json.dumps(meta))
            cfg["nbest_path"].write_text(json.dumps(nbest))
            evaluate.predictions_path(cfg).write_text("\n".join(rows))
            evaluate.main(cfg)
            report = (root / "wer_report.txt").read_text(encoding="utf-8")
            metrics = json.loads((root / "metrics.json").read_text())
            self.assertIn("oracle_nbest", report)
            self.assertIn("oracle_nbest", metrics)
            self.assertNotIn("oracle_compositional", report)
            self.assertNotIn("oracle_compositional", metrics)
            worst = report.split("Worst utterances - gensec_zero_shot\n")[1].split("\n\n")[0]
            ranked = [line.split()[0] for line in worst.splitlines() if "sentence_wer=" in line]
            # All deletions tie at WER 1. Keep the first ten in prediction order.
            self.assertEqual(ranked, [row.split(",")[0] for row in rows if row.endswith(",")][:10])
            run_analysis.main(cfg)
            output = root / "analysis"
            result = json.loads((output / "statistical_metrics.json").read_text())
            self.assertEqual(result["overall"]["n"], 8)
            self.assertEqual(result["pooled"]["overall"]["children"], 9)
            with (output / "group_summary.csv").open(newline="") as stream:
                groups = {row["group"]: row for row in csv.DictReader(stream)}
            self.assertAlmostEqual(float(groups["LT"]["estimate"]), result["groups"]["LT"]["estimate"])
            self.assertIn(
                f"{result['adjusted']['estimate'] * 100:+.2f} pp",
                (output / "statistical_report.txt").read_text(),
            )
            self.assertEqual([r["retained"] for r in result["thresholds"]], [9, 8, 0])
            self.assertTrue(result["thresholds"][-1]["overlap_changed"])
            self.assertIn("Primary corpus-adjusted", (output / "statistical_report.txt").read_text())
            cfg["analysis"]["min_utterances"] = 10
            run_analysis.main(cfg)
            empty = json.loads((output / "statistical_metrics.json").read_text())
            self.assertIsNone(empty["adjusted"]["p"])
            cfg["analysis"]["min_utterances"] = 5
            run_analysis.main(cfg)
            self.assertEqual(json.loads((output / "statistical_metrics.json").read_text()), result)
            cfg["analysis"]["bootstrap_iterations"] += 1
            with self.assertRaisesRegex(ValueError, "Stage 5"):
                run_analysis.main(cfg)
            cfg["analysis"]["bootstrap_iterations"] -= 1
            self.assertIn("000", (output / "per_child_wer.csv").read_text())
            self.assertFalse((root / "RESULTS.md").exists())
            (output / "child_error_totals.csv").write_text("stale")
            with self.assertRaisesRegex(ValueError, "Stage 5"):
                run_analysis.main(cfg)
