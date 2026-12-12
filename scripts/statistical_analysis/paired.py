"""Marginal t intervals and within-child improvement summaries."""

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests


def unavailable(reason, estimate=None):
    return {
        "status": "unavailable",
        "reason": reason,
        "estimate": estimate,
        "se": None,
        "df": None,
        "t": None,
        "p": None,
        "ci_low": None,
        "ci_high": None,
    }


def t_summary(estimate, se, df, alpha):
    if not np.isfinite([estimate, se, df]).all() or se <= np.finfo(float).eps or df <= 0:
        return unavailable("Invalid standard error or degrees of freedom", estimate)
    t = estimate / se
    margin = stats.t.ppf(1 - alpha / 2, df) * se
    return {
        "status": "ok",
        "estimate": estimate,
        "se": se,
        "df": df,
        "t": t,
        "p": 2 * stats.t.sf(abs(t), df),
        "ci_low": estimate - margin,
        "ci_high": estimate + margin,
    }


def holm(rows):
    valid = [row for row in rows if row["p"] is not None]
    for row in rows:
        row.update(p_holm=None, family_size=len(valid))
    if valid:
        adjusted = multipletests([row["p"] for row in valid], method="holm")[1]
        for row, p in zip(valid, adjusted):
            row["p_holm"] = p


def paired_improvement(frame, alpha):
    n = len(frame)
    if not n:
        return dict(n=0, **unavailable("No eligible children"))
    x = frame.improvement.to_numpy()
    sd = x.std(ddof=1) if n >= 2 else None
    test = (
        t_summary(x.mean(), sd / np.sqrt(n), n - 1, alpha)
        if n >= 2
        else unavailable("Only one child", x.mean())
    )
    delta = frame.whisper_errors - frame.gensec_errors
    for key, mask in (("improved", delta > 0), ("unchanged", delta == 0), ("worsened", delta < 0)):
        test[key] = int(mask.sum())
        test[key + "_fraction"] = test[key] / n
    return dict(
        n=n,
        whisper_wer=frame.whisper_wer.mean(),
        gensec_wer=frame.gensec_wer.mean(),
        median=np.median(x),
        sd=sd,
        dz=x.mean() / sd if test["status"] == "ok" else None,
        shapiro_p=stats.shapiro(x).pvalue if 3 <= n <= 5000 and np.ptp(x) > 0 else None,
        **test,
    )


def within_group_analysis(frame, alpha):
    results = {g: paired_improvement(frame.loc[frame.group == g], alpha) for g in ("LT", "TD")}
    holm(list(results.values()))
    return results
