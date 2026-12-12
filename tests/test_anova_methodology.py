"""Regression coverage for dynamic corpus overlap."""

import unittest
from unittest.mock import patch

from test_group_comparison import fixture

from scripts.statistical_analysis import sensitivity
from scripts.statistical_analysis.group_comparison import adjusted_group_comparison


class CorpusMatchedTests(unittest.TestCase):
    def test_single_group_corpus_does_not_block_permutation(self):
        frame = fixture(0.02)
        frame.loc[frame.index[-2:], "corpus"] = "TD-only"
        fit = adjusted_group_comparison(frame, 0.05)
        self.assertEqual(set(fit["weights"]), {"X", "Y"})
        original = sensitivity.fit_hc3

        def check(y, x):
            self.assertEqual(len(x), 14)
            for flag, n in [(0, 6), (1, 2)]:
                self.assertEqual(x[x[:, 2] == flag, 1].sum(), n)
            return original(y, x)

        with patch.object(sensitivity, "fit_hc3", side_effect=check) as fitted:
            sensitivity.stratified_permutation(frame, fit, 30, 42)
        self.assertEqual(fitted.call_count, 30)
