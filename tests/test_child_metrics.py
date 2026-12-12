import unittest

from scripts.evaluate import score_row
from scripts.statistical_analysis.child_metrics import aggregate_child_errors


class ChildTests(unittest.TestCase):
    def test_join(self):
        meta = {uid: {"child_id": "a", "group": "LT", "corpus": "X"} for uid in ("1", "2")}
        rows = [score_row(("1", "a", "")), score_row(("2", "a b c", "a b c"))]
        child = aggregate_child_errors(rows, rows, meta).iloc[0]
        self.assertEqual((child.whisper_errors, child.ref_words), (1, 4))
        for other in (rows[::-1], rows[:1], [rows[0]._replace(truth="x"), rows[1]]):
            with self.assertRaises(ValueError):
                aggregate_child_errors(rows, other, meta)
        with self.assertRaises(ValueError):
            aggregate_child_errors(rows, rows, {})
        meta["1"]["group"] = "TD"
        with self.assertRaises(ValueError):
            aggregate_child_errors(rows, rows, meta)
