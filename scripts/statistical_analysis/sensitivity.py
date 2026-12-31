"""Sensitivity to label exchange, corpus weighting and eligibility."""

import numpy as np

from .child_metrics import find_shared_corpora, select_eligible_children
from .group_comparison import (
    adjusted_group_comparison,
    design,
    fit_hc3,
    weighted_contrast,
    welch_comparison,
)
from .paired import unavailable


def stratified_permutation(frame, adjusted, iterations, seed):
    if adjusted["t"] is None:
        return {"status": "unavailable", "reason": adjusted["reason"], "p": None}
    shared = frame.loc[frame.corpus.isin(adjusted["weights"])].sort_values("child_id")
    strata = list(shared.groupby("corpus").indices.values())
    x = design(shared)
    labels = x[:, 1].copy()
    y = shared.improvement.to_numpy()
    rng = np.random.default_rng([seed, 4])
    extreme = invalid = 0
    observed = abs(adjusted["t"])
    for _ in range(iterations):
        for indices in strata:
            x[indices, 1] = rng.permutation(labels[indices])
        fit = fit_hc3(y, x)
        se = fit.bse[1]
        if not np.isfinite(fit.params[1]) or not np.isfinite(se) or se <= np.finfo(float).eps:
            invalid += 1
        elif abs(fit.params[1] / se) >= observed - 1e-12 * max(1, observed):
            extreme += 1
    result = {"iterations": iterations, "seed": seed, "extreme": extreme, "invalid": invalid}
    if invalid:
        return dict(**result, status="unavailable", reason="Undefined permuted statistic", p=None)
    # Phipson-Smyth (+1) correction avoids zero p-values in Monte Carlo permutation tests.
    return dict(**result, status="ok", p=(extreme + 1) / (iterations + 1))


def equal_corpus_comparison(frame, alpha):
    shared = find_shared_corpora(frame)
    if not shared:
        return unavailable("No shared corpus")
    return weighted_contrast(frame, {c: 1 / len(shared) for c in shared}, alpha)


def threshold_sensitivity(frame, settings, primary):
    rows = []
    alpha = settings["alpha"]
    for cutoff in settings["sensitivity_thresholds"]:
        subset = select_eligible_children(frame, cutoff)
        if cutoff == settings["min_utterances"]:
            unadjusted, adjusted = primary["unadjusted"], primary["adjusted"]
        else:
            unadjusted = welch_comparison(subset, alpha)
            adjusted = adjusted_group_comparison(subset, alpha)
        shared = list(adjusted["weights"])
        row = {
            "threshold": cutoff,
            "retained": len(subset),
            "excluded": len(frame) - len(subset),
            "shared": shared,
            "overlap_changed": shared != list(primary["adjusted"]["weights"]),
            "overall": subset.improvement.mean() if len(subset) else None,
            "composition": {
                c: part.group.value_counts().to_dict() for c, part in subset.groupby("corpus")
            },
        }
        for group in ("LT", "TD"):
            gains = subset.loc[subset.group == group, "improvement"]
            row[group] = gains.mean() if len(gains) else None
            row[f"n_{group}"] = len(gains)
        for label, result in (("adjusted", adjusted), ("unadjusted", unadjusted)):
            for key in ("estimate", "ci_low", "ci_high", "status", "reason"):
                row[f"{label}_{key}"] = result.get(key)
        rows.append(row)
    return rows
