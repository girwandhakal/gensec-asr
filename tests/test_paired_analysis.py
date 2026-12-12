import unittest

import pandas as pd

from scripts.statistical_analysis.paired import (
    paired_improvement,
    within_group_analysis,
)


class PairedTests(unittest.TestCase):
    def test_holm_and_ties(self):
        frame = pd.DataFrame(
            {
                "group": ["LT"] * 3 + ["TD"] * 3,
                "whisper_errors": [2] * 6,
                "gensec_errors": [2, 1, 0] * 2,
                "whisper_wer": [0.2] * 6,
                "gensec_wer": [0.2, 0.1, 0] * 2,
                "improvement": [0, 0.1, 0.2] * 2,
            }
        )
        row = within_group_analysis(frame, 0.05)["LT"]
        self.assertAlmostEqual(row["dz"], 1)
        self.assertAlmostEqual(row["sd"], 0.1)
        self.assertAlmostEqual(row["t"], 3**0.5)
        self.assertAlmostEqual(row["p_holm"], 2 * row["p"])
        self.assertEqual(row["unchanged"], 1)
        self.assertIsNone(paired_improvement(frame.iloc[[0, 3]], 0.05)["p"])
