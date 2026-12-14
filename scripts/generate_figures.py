"""Render the publication figures from saved pipeline outputs."""

import json

from config import baseline_system, load_config, recognizer_label
from figures import (
    figure_1_pipeline_overview,
    figure_2_dataset_selection_flow,
    figure_3_whisper_decoding,
    figure_4_wer_by_reference_length,
    figure_5_word_errors_by_type,
    figure_6_wer_change_by_corpus,
    figure_7_unique_hypotheses_histogram,
    figure_8_reference_import_flow,
)


def main(config: dict | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    config = config or load_config()
    metrics_path = config["results_dir"] / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    label = recognizer_label(config)
    baseline = baseline_system(config)
    model_label = config.get("model_display_name", f"{label} + FLAN-T5")
    length_rows = figure_4_wer_by_reference_length.figure_rows(metrics, baseline)
    error_rows = figure_5_word_errors_by_type.error_type_rows(
        metrics, model_label, baseline_key=baseline, baseline_label=label
    )
    corpus_rows = figure_6_wer_change_by_corpus.corpus_rows(metrics, baseline)

    figure_1_pipeline_overview.render(config)
    figure_2_dataset_selection_flow.render(config)
    if baseline == "whisper_1best":
        figure_3_whisper_decoding.render(config)
    figure_4_wer_by_reference_length.render(config, length_rows, model_label)
    figure_5_word_errors_by_type.render(config, error_rows)
    figure_6_wer_change_by_corpus.render(config, corpus_rows)
    figure_7_unique_hypotheses_histogram.render(config)
    figure_8_reference_import_flow.render(config)


if __name__ == "__main__":
    main()
