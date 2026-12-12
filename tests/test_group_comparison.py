import unittest

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from scripts.statistical_analysis.group_comparison import (
    adjusted_group_comparison,
    welch_comparison,
)


def fixture(shift=0):
    rows = []
    for corpus, n, gain in [("X", 6, 10), ("Y", 2, 2)]:
        for group, count in [("LT", n), ("TD", 8 - n)]:
            for i in range(count):
                rows.append(
                    {
                        "child_id": str(len(rows)),
                        "corpus": corpus,
                        "group": group,
                        "improvement": (gain + (-1) ** i) / 100 + (shift if group == "LT" else 0),
                        "n_utterances": 5,
                    }
                )
    return pd.DataFrame(rows)


class ComparisonTests(unittest.TestCase):
    def test_confounding(self):
        for shift in (0, 0.03):
            data = fixture(shift)
            self.assertAlmostEqual(welch_comparison(data, 0.05)["estimate"], 0.04 + shift)
            fit = adjusted_group_comparison(data, 0.05)
            self.assertAlmostEqual(fit["estimate"], shift)
            self.assertEqual(fit["df"], 13)
            self.assertEqual(fit["weights"], {"X": 0.5, "Y": 0.5})

    def test_no_overlap(self):
        data = fixture()
        self.assertIsNone(adjusted_group_comparison(data[data.group == "LT"], 0.05)["estimate"])

    def test_independent_sandwich_and_welch(self):
        data = fixture(0.03).iloc[:-1]
        x = np.column_stack((np.ones(len(data)), data.group == "LT", data.corpus == "Y"))
        left = np.linalg.inv(x.T @ x) @ x.T
        y = data.improvement.to_numpy()
        residuals = (y - x @ left @ y) / (1 - np.diag(x @ left))
        expected = np.linalg.norm(left[1] * residuals)
        fit = adjusted_group_comparison(data, 0.05)
        self.assertAlmostEqual(fit["se"], expected)
        t = ttest_ind(
            *(data.loc[data.group == g, "improvement"] for g in ["LT", "TD"]), equal_var=False
        )
        self.assertAlmostEqual(welch_comparison(data, 0.05)["p"], t.pvalue)

    def test_singleton_and_single_corpus(self):
        data = fixture(0.03).iloc[:8]
        self.assertAlmostEqual(adjusted_group_comparison(data, 0.05)["estimate"], 0.03)
        self.assertIsNone(adjusted_group_comparison(data.iloc[:-1], 0.05)["se"])
        self.assertIsNone(welch_comparison(data.iloc[:-1], 0.05)["p"])
