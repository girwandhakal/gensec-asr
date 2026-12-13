"""Check child isolation without loading models or running training."""

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from scripts.child_splits import make_splits, split_fingerprint, write_splits


class ChildSplitTests(unittest.TestCase):
    def setUp(self):
        self.metadata = {}
        for group in ["LT", "TD"]:
            for child in range(12):
                for recording in range(3):
                    for turn in range(4):
                        uid = f"{group}{child}t{recording}_0_100_{turn}"
                        self.metadata[uid] = {"child_id": f"X::{group}{child}", "group": group}
        self.examples = pd.DataFrame({"id": list(self.metadata)})
        self.config = {"test_size": 0.2, "eval_size": 0.1, "seed": 42}

    def children(self, frame):
        return {self.metadata[uid]["child_id"] for uid in frame.id}

    def test_all_recordings_stay_with_child_across_three_partitions(self):
        parts = make_splits(self.examples, self.config, self.metadata)
        for i, left in enumerate(parts):
            self.assertFalse(left.empty)
            self.assertEqual({self.metadata[uid]["group"] for uid in left.id}, {"LT", "TD"})
            for right in parts[i + 1:]:
                self.assertTrue(self.children(left).isdisjoint(self.children(right)))
        self.assertEqual(set().union(*(set(part.id) for part in parts)), set(self.examples.id))
        self.assertEqual(sum(len(part) for part in parts), len(self.examples))

    def test_selection_does_not_depend_on_row_order(self):
        first = make_splits(self.examples, self.config, self.metadata)
        shuffled = make_splits(self.examples.sample(frac=1, random_state=7), self.config, self.metadata)
        for left, right in zip(first, shuffled):
            self.assertEqual(set(left.id), set(right.id))

    def test_saves_each_partition(self):
        splits = make_splits(self.examples, self.config, self.metadata)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_splits(splits, root)
            for name, frame in zip(("train", "validation", "test"), splits, strict=True):
                saved = pd.read_csv(root / f"{name}_split.csv")
                self.assertEqual(saved.id.tolist(), frame.id.tolist())

    def test_missing_child_id_is_rejected(self):
        self.metadata[self.examples.iloc[0].id]["child_id"] = ""
        with self.assertRaisesRegex(ValueError, "Missing child ID"):
            make_splits(self.examples, self.config, self.metadata)

    def test_validation_samples_children_within_group_and_corpus(self):
        for meta in self.metadata.values():
            child_number = int(meta["child_id"].split(meta["group"])[-1])
            meta["corpus"] = "CorpusA" if child_number < 6 else "CorpusB"
        train, validation, _ = make_splits(self.examples, self.config, self.metadata)
        self.assertFalse(self.children(train) & self.children(validation))
        strata = {(self.metadata[uid]["group"], self.metadata[uid]["corpus"],
                   self.metadata[uid]["child_id"]) for uid in validation.id}
        self.assertEqual({(group, corpus) for group, corpus, _ in strata},
                         {(group, corpus) for group in ("LT", "TD")
                          for corpus in ("CorpusA", "CorpusB")})
        self.assertEqual(len(strata), 4)

    def test_fingerprint_changes_when_test_membership_changes_at_same_size(self):
        before = make_splits(self.examples, self.config, self.metadata)
        train_child = min(child for child in self.children(before.train) if "LT" in child)
        test_child = min(child for child in self.children(before.test) if "LT" in child)
        swap = {train_child: test_child, test_child: train_child}
        for row in self.metadata.values():
            row["child_id"] = swap.get(row["child_id"], row["child_id"])

        after = make_splits(self.examples, self.config, self.metadata)
        self.assertEqual(len(before.test), len(after.test))
        self.assertNotEqual(split_fingerprint(before.test), split_fingerprint(after.test))


if __name__ == "__main__":
    unittest.main()
