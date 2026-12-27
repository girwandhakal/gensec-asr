"""Stage 6. Analyze the complete Stage 5 handoff without rerunning inference."""

import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import GENSEC_SYSTEM, baseline_system, load_config, predictions_path, recognizer_label
from error_analysis import (
    SpacyPOSTagger,
    build_analysis,
    extract_utterance_errors,
    verify_reconciliation,
    write_error_analysis,
)
from reference_io import read_prediction_rows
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
    if "pasketti_revision" in config:
        provenance["recognizer"] = recognizer_label(config)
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


def run_linguistic_error_analysis(
    config: dict, predictions: Path, metrics: dict, output_dir: Path, tagger=None
) -> str:
    """Run context-aware POS error analysis and reconcile against Stage 5 metrics."""
    settings = config["error_analysis"]
    rows = read_prediction_rows(predictions)
    metadata = json.loads(config["metadata_path"].read_text(encoding="utf-8"))
    systems = {
        baseline_system(config): "one_best",
        GENSEC_SYSTEM: "prediction",
    }
    tagger = tagger or SpacyPOSTagger(
        model_name=settings["spacy_model"],
        batch_size=settings["batch_size"],
    )
    records, _ = extract_utterance_errors(rows, metadata, systems, tagger)
    reconciliation = verify_reconciliation(records, metrics)
    provenance = {
        **tagger.metadata(),
        "predictions_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
        "totals_sha256": metrics["totals_sha256"],
        "settings": dict(settings),
    }
    analysis = build_analysis(records, settings, reconciliation, provenance)
    return write_error_analysis(output_dir, analysis)


def main(config=None):
    config = config or load_config()
    predictions = predictions_path(config)
    frame, metrics = child_metrics.load_totals(config, predictions)
    eligible, results = analyze(frame, metrics, config)
    output = config["results_dir"] / "analysis"
    text = report.write_analysis_metrics(output, eligible, results)
    print(text)
    if config.get("error_analysis", {}).get("enabled", False):
        error_text = run_linguistic_error_analysis(
            config, predictions, metrics, output / "error_analysis"
        )
        print(error_text)


if __name__ == "__main__":
    main()
