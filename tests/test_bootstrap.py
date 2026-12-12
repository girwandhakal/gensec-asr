import unittest

import numpy as np
import pandas as pd

from scripts.statistical_analysis.bootstrap import bootstrap_pooled_wer, pooled_draws


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            {
                "child_id": ["A", "B"],
                "group": ["LT", "LT"],
                "n_utterances": [2, 1],
                "ref_words": [8, 4],
                "whisper_errors": [6, 2],
                "gensec_errors": [3, 3],
            }
        )
        self.settings = {"alpha": 0.05, "bootstrap_iterations": 100}

    def test_forced_pairs(self):
        indices = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        draws = pooled_draws(self.frame, indices)
        np.testing.assert_allclose(draws["reduction"], [0.5, 0.25, 0.25, -0.5])
        np.testing.assert_allclose(draws["absolute"], [0.375, 1 / 6, 1 / 6, -0.25])

    def test_seed_and_zero_denominator(self):
        def run(frame):
            return bootstrap_pooled_wer(frame, self.settings, 42)

        self.assertEqual(run(self.frame), run(self.frame.iloc[::-1]))
        self.assertEqual(run(self.frame)["overall"]["reduction"], 0.25)
        self.frame.loc[0, "whisper_errors"] = 0
        result = run(self.frame)["overall"]
        self.assertEqual(result["reduction"], -2)
        self.assertIsNone(result["ci_low"])
        self.assertIsNotNone(result["absolute"]["ci_low"])

    def test_group_gap_draw_order(self):
        td = self.frame.assign(child_id=["C", "D"], group="TD", gensec_errors=[2, 2])
        result = bootstrap_pooled_wer(pd.concat([self.frame, td]), self.settings, 42)
        self.assertEqual(result["TD_minus_LT"]["difference"], 0.25)
        lt_indices, td_indices = [
            np.random.default_rng([42, i]).integers(2, size=(100, 2)) for i in (1, 2)
        ]
        gaps = (
            pooled_draws(td, td_indices)["reduction"]
            - pooled_draws(self.frame, lt_indices)["reduction"]
        )
        self.assertAlmostEqual(result["TD_minus_LT"]["ci_low"], np.quantile(gaps, 0.025))
        split = self.frame.assign(n_utterances=[3, 1])
        self.assertEqual(
            bootstrap_pooled_wer(split, self.settings, 42)["LT"]["ci_low"], result["LT"]["ci_low"]
        )

    def test_single_child_and_zero_baseline(self):
        one = bootstrap_pooled_wer(self.frame.iloc[:1], self.settings, 42)
        self.assertEqual(one["overall"]["reduction"], 0.5)
        self.assertIsNone(one["overall"]["ci_high"])
        self.assertIsNone(one["TD_minus_LT"]["difference"])
        zero = bootstrap_pooled_wer(self.frame.assign(whisper_errors=0), self.settings, 42)
        self.assertIsNone(zero["overall"]["reduction"])
        self.assertEqual(zero["overall"]["undefined_draws"], 100)
