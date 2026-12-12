"""Unfiltered Stage 5 counts and reproducible Stage 6 populations."""

import hashlib
import json
from pathlib import Path

import pandas as pd

VERSION = "paired-child-v1"
ERRORS = ("substitutions", "deletions", "insertions")
SYSTEMS = ("whisper", "gensec")
IDENTITY = ["child_id", "group", "corpus"]
COUNTS = ["n_utterances", "ref_words"] + [
    f"{system}_{key}" for system in SYSTEMS for key in (*ERRORS, "errors")
]
CHILD_COLUMNS = IDENTITY + COUNTS[:2] + ["whisper_wer", "gensec_wer", "improvement"]


def digest(path):
    if not path.is_file():
        raise ValueError(f"Missing {path}. Restore the scoring inputs and rerun Stage 5.")
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def provenance(config, predictions):
    scripts = Path(__file__).resolve().parents[1]
    inputs = {
        "predictions": predictions,
        "metadata": config["metadata_path"],
        "candidates": config["nbest_path"],
    }
    for name in (
        "evaluate.py",
        "text.py",
        "reference_io.py",
        "statistical_analysis/child_metrics.py",
        "statistical_analysis/bootstrap.py",
    ):
        inputs[name] = scripts / name
    settings = config["analysis"]
    return {
        "version": VERSION,
        "mode": config["inference_modes"][0],
        "seed": config["seed"],
        "iterations": settings["bootstrap_iterations"],
        "alpha": settings["alpha"],
        "fingerprints": {key: digest(path) for key, path in inputs.items()},
    }


def aggregate_child_errors(baseline, corrected, metadata):
    rows = []
    seen = set()
    for base, system in zip(baseline, corrected, strict=True):
        uid = base.uid
        if not uid or uid in seen or (uid, base.truth) != (system.uid, system.truth):
            raise ValueError(f"Duplicate or mismatched paired utterance {uid}")
        seen.add(uid)
        meta = metadata.get(uid, {})
        row = {key: meta.get(key) for key in IDENTITY}
        valid = all(isinstance(v, str) and v and v == v.strip() for v in row.values())
        if not valid or row["group"] not in ("LT", "TD") or not base.words:
            raise ValueError(f"Invalid reference or child metadata for {uid}")
        row.update(n_utterances=1, ref_words=base.words)
        for name, item in zip(SYSTEMS, (base, system)):
            row.update({f"{name}_{k}": v for k, v in zip(ERRORS, item.errors)})
            row[f"{name}_errors"] = sum(item.errors)
        rows.append(row)
    if not rows:
        raise ValueError("No paired utterances")
    frame = pd.DataFrame(rows)
    totals = frame.groupby(IDENTITY, as_index=False)[COUNTS].sum()
    validate_child_metrics(totals)
    for key in ("group", "corpus"):
        if not frame.groupby(key)[COUNTS].sum().equals(totals.groupby(key)[COUNTS].sum()):
            raise ValueError(f"Unreconciled child totals by {key}")
    return totals


def validate_child_metrics(frame):
    duplicates = frame.child_id.duplicated(keep=False)
    if duplicates.any():
        raise ValueError(
            f"Conflicting corpus/group or duplicate children: {frame.child_id[duplicates].tolist()}"
        )
    if (
        frame.empty
        or not frame.group.isin(["LT", "TD"]).all()
        or any(frame[k].isna().any() or frame[k].str.strip().eq("").any() for k in IDENTITY)
    ):
        raise ValueError("Invalid child identity, corpus or developmental group")
    if (
        any(not pd.api.types.is_integer_dtype(frame[k]) for k in COUNTS)
        or (frame[COUNTS] < 0).any().any()
        or (frame[COUNTS[:2]] == 0).any().any()
    ):
        raise ValueError("Invalid child error counts or denominators")
    for system in SYSTEMS:
        errors = frame[[f"{system}_{key}" for key in ERRORS]].sum(axis=1)
        if not errors.equals(frame[f"{system}_errors"]):
            raise ValueError(f"Inconsistent {system} error counts")


def load_totals(config, predictions):
    root = config["results_dir"]
    path = root / "analysis/child_error_totals.csv"
    message = "Missing or stale child totals. Rerun Stage 5 (scripts/evaluate.py)."
    if not path.exists() or not (root / "metrics.json").exists():
        raise ValueError(message)
    metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    if metrics.get("totals_sha256") != digest(path) or metrics.get("scoring") != provenance(
        config, predictions
    ):
        raise ValueError(message)
    frame = pd.read_csv(path, dtype={key: str for key in IDENTITY}, keep_default_na=False)
    validate_child_metrics(frame)
    return calculate_child_metrics(frame), metrics


def calculate_child_metrics(frame):
    frame = frame.sort_values(["group", "child_id"]).reset_index(drop=True)
    for system in SYSTEMS:
        frame[f"{system}_wer"] = frame[f"{system}_errors"] / frame.ref_words
    frame["improvement"] = frame.whisper_wer - frame.gensec_wer
    return frame


def select_eligible_children(frame, minimum):
    return frame.loc[frame.n_utterances >= minimum]


def find_shared_corpora(frame):
    counts = frame.groupby("corpus").group.nunique()
    return counts[counts == 2].index.tolist()


def summarize_population(frame, minimum):
    eligible = select_eligible_children(frame, minimum)
    shared = find_shared_corpora(eligible)
    rows = []
    for (corpus, group), subset in frame.groupby(["corpus", "group"]):
        keep = subset.n_utterances >= minimum
        for population in ("all", "eligible", "shared"):
            below = ~keep & (population != "all")
            unmatched = keep & (population == "shared" and corpus not in shared)
            mask = ~(below | unmatched)
            rows.append(
                {
                    "threshold": minimum,
                    "population": population,
                    "corpus": corpus,
                    "group": group,
                    "children": int(mask.sum()),
                    "utterances": int(subset.n_utterances[mask].sum()),
                    "excluded_children": int((~mask).sum()),
                    "excluded_utterances": int(subset.n_utterances[~mask].sum()),
                    "below_minimum": int(below.sum()),
                    "below_minimum_utterances": int(subset.n_utterances[below].sum()),
                    "no_overlap": int(unmatched.sum()),
                    "no_overlap_utterances": int(subset.n_utterances[unmatched].sum()),
                }
            )
    return rows
