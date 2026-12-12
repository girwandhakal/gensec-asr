"""Stage 6. Analyze the complete Stage 5 handoff without rerunning inference."""

import sys
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import load_config, predictions_path
from statistical_analysis import (
    child_metrics,
    group_comparison,
    paired,
    report,
    sensitivity,
)
from statistical_analysis.bootstrap import bootstrap_mean_improvement


def analyze(frame, metrics, config):
    settings = config["analysis"]
    alpha = settings["alpha"]
    eligible = child_metrics.select_eligible_children(frame, settings["min_utterances"])
    adjusted = group_comparison.adjusted_group_comparison(eligible, alpha)
    shared = eligible.loc[eligible.corpus.isin(adjusted["weights"])]
    populations = {}
    for key, data in (("all", frame), ("eligible", eligible), ("shared", shared)):
        populations[key] = {
            "children": len(data),
            "utterances": int(data.n_utterances.sum()),
            "LT": int((data.group == "LT").sum()),
            "TD": int((data.group == "TD").sum()),
        }
    corpora = group_comparison.within_corpus_comparisons(eligible, alpha)
    for row in corpora:
        row["weight"] = adjusted["weights"].get(row["corpus"], 0.0)
    provenance = dict(
        **metrics["scoring"],
        settings=settings,
        totals_sha256=metrics["totals_sha256"],
        bootstrap_method=metrics["bootstrap_method"],
        packages={k: version(k) for k in ("numpy", "scipy", "statsmodels", "pandas")},
    )
    results = {
        "provenance": provenance,
        "populations": populations,
        "pooled": metrics["significance"],
        "population_rows": [
            row
            for threshold in settings["sensitivity_thresholds"]
            for row in child_metrics.summarize_population(frame, threshold)
        ],
        "overall": paired.paired_improvement(eligible, alpha),
        "mean_bootstrap": bootstrap_mean_improvement(
            eligible.improvement.to_numpy(), settings, config["seed"]
        ),
        "groups": paired.within_group_analysis(eligible, alpha),
        "unadjusted": group_comparison.welch_comparison(eligible, alpha),
        "adjusted": adjusted,
        "corpora": corpora,
        "permutation": sensitivity.stratified_permutation(
            shared, adjusted, settings["permutation_iterations"], config["seed"]
        ),
        "equal_corpus": sensitivity.equal_corpus_comparison(shared, alpha),
    }
    results["thresholds"] = sensitivity.threshold_sensitivity(frame, settings, results)
    return eligible, results


def main(config=None):
    config = config or load_config()
    predictions = predictions_path(config, config["inference_modes"][0])
    frame, metrics = child_metrics.load_totals(config, predictions)
    eligible, results = analyze(frame, metrics, config)
    output = config["results_dir"] / "analysis"
    text = report.write_analysis_metrics(output, eligible, results)
    print(text)
    if config.get("update_results_document"):
        document = config["config_path"].parent.parent / "RESULTS.md"
        document.write_text(report.render_results_markdown(text), encoding="utf-8")


if __name__ == "__main__":
    main()
