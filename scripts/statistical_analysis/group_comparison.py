"""All Stage 6 contrasts are LT minus TD in absolute child WER gain."""

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS

from .paired import holm, t_summary, unavailable


def weighted_contrast(frame, weights, alpha):
    """Independent cell contributions for Welch and equal-corpus intervals."""
    estimate = variance = denominator = 0.0
    for corpus, weight in weights.items():
        subset = frame if corpus is None else frame.loc[frame.corpus == corpus]
        for group, sign in (("LT", 1), ("TD", -1)):
            values = subset.loc[subset.group == group, "improvement"]
            n = len(values)
            if not n:
                return unavailable("One developmental group absent")
            estimate += sign * weight * values.mean()
            if n == 1:
                variance = np.nan
                continue
            contribution = weight**2 * values.var(ddof=1) / n
            variance += contribution
            denominator += contribution**2 / (n - 1)
    if not np.isfinite(variance) or not denominator:
        return unavailable("Singleton cell or zero variance", estimate)
    return t_summary(estimate, np.sqrt(variance), variance**2 / denominator, alpha)


def welch_comparison(frame, alpha):
    return dict(
        n_lt=int((frame.group == "LT").sum()),
        n_td=int((frame.group == "TD").sum()),
        **weighted_contrast(frame, {None: 1.0}, alpha),
    )


def corpus_weights(frame):
    """Compute Mantel-Haenszel variance-minimizing weights across overlapping corpora."""
    weights = {}
    for corpus, subset in frame.groupby("corpus"):
        lt = int((subset.group == "LT").sum())
        if 0 < lt < len(subset):
            weights[corpus] = lt * (len(subset) - lt) / len(subset)
    total = sum(weights.values())
    return {key: value / total for key, value in weights.items()}


def design(frame):
    indicators = pd.get_dummies(frame.corpus, drop_first=True, dtype=float)
    return np.column_stack((np.ones(len(frame)), frame.group == "LT", indicators))


def fit_hc3(y, x):
    return OLS(y, x).fit(cov_type="HC3", use_t=True)


def adjusted_group_comparison(frame, alpha):
    weights = corpus_weights(frame)
    shared = frame.loc[frame.corpus.isin(weights)]
    info = {
        "n": len(shared),
        "n_lt": int((shared.group == "LT").sum()),
        "n_td": int((shared.group == "TD").sum()),
        "weights": weights,
    }
    if not weights:
        return {**info, **unavailable("No shared corpus")}
    x = design(shared)
    y = shared.improvement.to_numpy()
    cell = shared.groupby(["corpus", "group"]).improvement.mean().unstack()
    expected = float(sum(w * (cell.loc[c, "LT"] - cell.loc[c, "TD"]) for c, w in weights.items()))
    if np.linalg.matrix_rank(x) < x.shape[1] or len(y) <= x.shape[1]:
        return {**info, **unavailable("Insufficient residual degrees of freedom", expected)}
    # HC3 divides residuals by (1 - h_ii), so any unit-leverage row makes SE undefined.
    leverage = np.sum(x * np.linalg.pinv(x).T, axis=1)
    if np.any(leverage >= 1 - 1e-12):
        return {**info, **unavailable("Unit leverage", expected)}
    fit = fit_hc3(y, x)
    if not np.isclose(fit.params[1], expected, atol=1e-12, rtol=1e-10):
        raise ValueError("Adjusted gain does not reconcile with corpus weights")
    return {**info, **t_summary(fit.params[1], fit.bse[1], fit.df_resid, alpha)}


def within_corpus_comparisons(frame, alpha):
    rows = []
    for corpus, subset in frame.groupby("corpus"):
        row = dict(corpus=corpus, **welch_comparison(subset, alpha))
        row["sparse_cell"] = 1 in (row["n_lt"], row["n_td"])
        for group, children in subset.groupby("group"):
            for column in ("whisper_wer", "gensec_wer", "improvement"):
                row[f"{group}_{column}"] = children[column].mean()
        rows.append(row)
    holm(rows)
    return rows
