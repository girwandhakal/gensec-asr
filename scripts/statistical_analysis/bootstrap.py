"""Paired percentile intervals, with one sampling position per child."""

import numpy as np


def percentile_interval(values, alpha):
    invalid = int((~np.isfinite(values)).sum())
    if not len(values) or invalid:
        return {
            "ci_low": None,
            "ci_high": None,
            "undefined_draws": invalid,
            "status": "unavailable",
            "reason": "zero baseline draws" if invalid else "fewer than two children",
        }
    low, high = np.quantile(values, [alpha / 2, 1 - alpha / 2], method="linear")
    return {"ci_low": float(low), "ci_high": float(high), "status": "ok"}


def pooled_draws(frame, indices):
    b, g, w = (
        frame[key].to_numpy()[indices].sum(axis=1)
        for key in ("whisper_errors", "gensec_errors", "ref_words")
    )
    relative = np.divide(b - g, b, out=np.full(len(b), np.nan), where=b != 0)
    return {"whisper_wer": b / w, "gensec_wer": g / w, "absolute": (b - g) / w, "reduction": relative}


def bootstrap_pooled_wer(frame, settings, seed):
    """Run paired child-cluster bootstrap intervals using independent RNG streams.

    Stream indices (0=overall, 1=LT, 2=TD) keep group draws reproducible and
    invariant to input row order after sorting by `child_id`.
    """
    frame = frame.sort_values("child_id")
    alpha = settings["alpha"]
    result, draws = {}, {}
    for stream, group in enumerate(("overall", "LT", "TD")):
        subset = frame if group == "overall" else frame.loc[frame.group == group]
        n = len(subset)
        if not n:
            continue
        rng = np.random.default_rng([seed, stream])
        count = settings["bootstrap_iterations"] if n >= 2 else 0
        samples = pooled_draws(subset, rng.integers(n, size=(count, n)))
        observed = pooled_draws(subset, np.arange(n)[None, :])
        draws[group] = samples["reduction"]
        row = {"children": n, "utterances": int(subset.n_utterances.sum())}
        for key, values in samples.items():
            point = float(observed[key][0])
            bounds = percentile_interval(values, alpha)
            if key == "reduction":
                row.update(reduction=point if np.isfinite(point) else None, **bounds)
            else:
                row[key] = dict(estimate=point, **bounds)
        result[group] = row
    if "LT" in draws and "TD" in draws:
        lt, td = result["LT"]["reduction"], result["TD"]["reduction"]
        gap = draws["TD"] - draws["LT"] if draws["LT"].size and draws["TD"].size else np.array([])
        result["TD_minus_LT"] = dict(
            difference=None if None in (lt, td) else td - lt, **percentile_interval(gap, alpha)
        )
    else:
        result["TD_minus_LT"] = {
            "difference": None,
            "ci_low": None,
            "ci_high": None,
            "status": "unavailable",
            "reason": "One developmental group absent",
        }
    return result


def bootstrap_mean_improvement(gains, settings, seed):
    rng = np.random.default_rng([seed, 3])
    means = np.array([])
    if len(gains) >= 2:
        means = rng.choice(gains, size=(settings["bootstrap_iterations"], len(gains))).mean(axis=1)
    return percentile_interval(means, settings["alpha"])


def format_pooled(summary, method):
    lines = [
        (
            f"Paired child-cluster bootstrap ({method['iterations']:,} draws, "
            f"{method['confidence']:.1%} percentile intervals)"
        )
    ]
    for label, row in summary.items():
        if label == "TD_minus_LT":
            records = [("Descriptive TD minus LT relative gap", row["difference"], row, True)]
        else:
            lines.append(f"{label}: {row['children']} children, {row['utterances']} utterances")
            records = [
                (key, row[key]["estimate"], row[key], key == "absolute")
                for key in ("whisper_wer", "gensec_wer", "absolute")
            ]
            records.append(("relative reduction", row["reduction"], row, False))
        for name, value, bounds, pp in records:
            unit = " pp" if pp else "%"
            point = "undefined" if value is None else f"{100 * value:.2f}{unit}"
            ci = (
                f"[{100 * bounds['ci_low']:.2f}, {100 * bounds['ci_high']:.2f}]{unit}"
                if bounds["status"] == "ok"
                else bounds["reason"]
            )
            lines.append(f"  {name}: {point}  CI {ci}")
    return lines
