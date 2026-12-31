"""Build and save the three child-disjoint correction partitions."""

import random
from pathlib import Path
from typing import NamedTuple

import pandas as pd


class ChildSplits(NamedTuple):
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def _hold_out(examples, metadata, seed, fraction, *, by_corpus=False):
    """Hold out whole children per stratum while keeping deterministic ordering.

    When `by_corpus=True`, validation targets a fraction of children per
    (group, corpus) stratum (leaving at least one child for training).
    Otherwise, test greedily takes whole children until closest to `fraction`
    of utterances per developmental group.
    """
    strata = {}
    for position, uid in enumerate(examples["id"]):
        row = metadata[uid]
        child = row["child_id"]
        if not child:
            raise ValueError(f"Missing child ID for {uid}")
        stratum = (row["group"], row.get("corpus", "unknown")) if by_corpus else row["group"]
        strata.setdefault(stratum, {}).setdefault(child, []).append(position)

    mask = pd.Series(False, index=range(len(examples)))
    for stratum, children in sorted(strata.items()):
        order = sorted(children)
        random.Random(f"{seed}:{stratum}").shuffle(order)
        total = sum(map(len, children.values()))
        if by_corpus:
            # Validation targets a fraction of children in each stratum.
            count = min(len(order) - 1, max(1, round(len(order) * fraction)))
            if count == 0:
                print(f"  WARNING: {stratum} has only 1 child; 0 held out for validation")
            selected = order[:count]
        else:
            # Test targets a fraction of utterances, taking whole children.
            target = fraction * total
            selected = []
            taken = 0
            for child in order:
                size = len(children[child])
                if taken and abs(taken + size - target) > abs(taken - target):
                    break
                selected.append(child)
                taken += size

        for child in selected:
            mask.iloc[children[child]] = True
        held_out = sum(len(children[child]) for child in selected)
        print(
            f"  {stratum}: {len(selected)}/{len(children)} children, "
            f"{held_out:,}/{total:,} utterances held out ({held_out / total:.1%})"
        )

    held_out = mask.to_numpy()
    return examples.iloc[~held_out], examples.iloc[held_out]


def make_splits(examples: pd.DataFrame, config: dict, metadata: dict) -> ChildSplits:
    print("Select test children by developmental group")
    pool, test = _hold_out(examples, metadata, config["seed"], config["test_size"])
    print("Select validation children by developmental group and corpus")
    train, validation = _hold_out(
        pool, metadata, config["seed"], config["eval_size"], by_corpus=True
    )
    splits = ChildSplits(train, validation, test)
    seen_children: set[str] = set()
    seen_transcripts: set[str] = set()
    for frame in splits:
        children = {metadata[uid]["child_id"] for uid in frame["id"]}
        # The clip ID starts with the source transcript's hash.
        transcripts = {uid.split("_", 1)[0] for uid in frame["id"]}
        if seen_children & children or seen_transcripts & transcripts:
            raise ValueError("Child or transcript leaked across partitions")
        seen_children.update(children)
        seen_transcripts.update(transcripts)
    print(f"Train: {len(train):,} | Validation: {len(validation):,} | Test: {len(test):,}")
    return splits


def write_splits(splits: ChildSplits, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in zip(("train", "validation", "test"), splits, strict=True):
        frame.to_csv(directory / f"{name}_split.csv", index=False)
