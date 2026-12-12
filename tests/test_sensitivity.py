import unittest
from types import SimpleNamespace
from unittest.mock import patch

from test_group_comparison import fixture

from scripts.statistical_analysis.group_comparison import adjusted_group_comparison
from scripts.statistical_analysis.sensitivity import (
    equal_corpus_comparison,
    stratified_permutation,
)


class SensitivityTests(unittest.TestCase):
    def test_permutation(self):
        frame = fixture(0.03)
        fit = adjusted_group_comparison(frame, 0.05)
        result = stratified_permutation(frame, fit, 100, 42)
        self.assertEqual(result, stratified_permutation(frame, fit, 100, 42))
        self.assertAlmostEqual(result["p"], (1 + result["extreme"]) / 101)
        self.assertAlmostEqual(equal_corpus_comparison(frame, 0.05)["estimate"], 0.03)

    def test_ties_and_undefined_draws(self):
        frame = fixture()
        fit = adjusted_group_comparison(frame, 0.05)
        with patch("scripts.statistical_analysis.sensitivity.fit_hc3") as model:
            model.return_value = SimpleNamespace(params=[0, fit["t"]], bse=[0, 1])
            self.assertEqual(stratified_permutation(frame, fit, 10, 42)["p"], 1)
            model.return_value = SimpleNamespace(params=[0, 0], bse=[0, 0])
            result = stratified_permutation(frame, fit, 10, 42)
            self.assertEqual(result["invalid"], 10)
            self.assertIsNone(result["p"])
            model.return_value = SimpleNamespace(params=[0, float("nan")], bse=[0, 1])
            self.assertIsNone(stratified_permutation(frame, fit, 10, 42)["p"])
