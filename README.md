# gensec-asr: generative speech error correction

Standard ASR throws information away. Whisper ranks many candidate transcripts
internally and you keep the top one — but on child speech, which is disfluent
and off-distribution, the correct word is often sitting in a candidate that was
discarded.

This project keeps the greedy Whisper baseline and up to four distinct sampled
alternatives per utterance. During fine-tuning and inference, the prompt asks
FLAN-T5 to copy one hypothesis verbatim. Fine-tuning uses human transcripts as
targets, and inference uses beam search, which can return text outside the list.
We compare the generated transcript with the Whisper baseline.

## Running it

One command. There are no manual steps.

```bash
sbatch bash_scripts/train.sh
```

All job output, including errors and stage progress, is written to
`training.txt` in the repository root. Each numbered stage logs when it starts,
finishes, or fails.

The job creates and activates `gensec_env` when needed, then invokes
`scripts/run_pipeline.py` for Whisper candidate generation, FLAN-T5 training,
inference, evaluation, and analysis. Intermediate data is under `data/`, the
FLAN checkpoint is under `work_directory/`, and current reports are under
`evaluation_results/`. The previous report is archived in `evaluation_history/`
when a new evaluation is ready. The correction input keeps at most five distinct
Whisper hypotheses, including a single hypothesis when sampling collapses.

Resubmitting an incomplete job reuses signed Whisper outputs and resumes
compatible FLAN epoch checkpoints. A changed dataset or training configuration
invalidates the checkpoint and predictions. After a successful fine-tune, the
signed final model is kept and temporary epoch checkpoints are removed. The
environment can also be created with:

```bash
conda env create -f envs/gensec_env.yml
```

If the job hits the walltime, submit the same script again and it picks up
where it stopped: n-best generation resumes from the clips it has already done,
and the two expensive stages (2 and 4) skip work that exists. The cheap stages
always rerun, so a dataset that has grown since the last run is picked up
rather than cached.

After more audio arrives, resubmit the same job. Stage 4 fingerprints the
processed examples, training settings, and partition membership. Changes to
training or validation invalidate the model checkpoint. Predictions also
depend on the test partition and inference settings.

### Compare Whisper Medium and Pasketti Word

```bash
sbatch bash_scripts/train.sh both
```

Use `sbatch bash_scripts/train.sh pasketti` for Pasketti Word only. The default
`sbatch bash_scripts/train.sh` still runs Whisper and writes reports directly
under `evaluation_results/`. A combined run writes complete report sets to
`evaluation_results/whisper-medium/` and `evaluation_results/pasketti-word/`,
then publishes `evaluation_results/comparison.csv` after checking both runs
against the same held-out utterances and references. The CSV reports 1-best,
corrected and oracle WER, gains, shared counts, and artifact fingerprints.

Both recognizers use the same child partitions and correction settings. The
comparison reuses saved Whisper partitions when available and validates their
references and child boundaries. It reuses compatible Whisper hypotheses,
FLAN-T5 checkpoints, and predictions at their existing paths. Pasketti keeps its
own hypotheses and predictions in `data/pasketti-word/`, checkpoints in
`work_directory/pasketti-word/`, and figures in `figure/pasketti-word/`.
Pasketti runs in an Apptainer or Singularity container built from the official
vLLM 0.14.0 CUDA image. The runtime needs to support unprivileged builds with
`--fakeroot`. The first Pasketti job builds the image under
`work_directory/`. Later jobs reuse the image keyed by the recipe and
requirements. During the build the requirements file lives under `/opt`,
outside the temporary paths Apptainer can mount from the host.

After changing the container or GPU environment, submit a startup check from
the HPC checkout before a full run:

```bash
sbatch --time=00:30:00 --output='startup-%j.log' --error='startup-%j.log' bash_scripts/train.sh both --check
```

The check builds or reuses the same image, verifies the Python dependencies,
runs a CUDA operation in the Pasketti container, and checks that the media
directory is visible inside it. Look for `GENSEC STARTUP CHECK PASSED` in the
job log. The check stops before model downloads, decoding, or training. To
inspect the completed job, run `sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed`.

If the build runs out of temporary space, set `APPTAINER_TMPDIR` or
`SINGULARITY_TMPDIR` to a writable scratch directory with room for the unpacked
image before submitting. A full Pasketti run downloads the checkpoint from
Hugging Face on first use.

Pasketti's published training corpora include some evaluation corpora, including
ENNI and Ellis Weismer. Check overlap at the speaker or recording level before
interpreting the comparison as a clean test of generalization.

## Layout

```text
configs/baseline.yaml     every path and hyperparameter
envs/                     conda environment and pinned requirements
bash_scripts/train.sh     the single entry point
scripts/                  the seven pipeline stages
data/                     generated artifacts (gitignored)
work_directory/           FLAN-T5 checkpoint (gitignored)
evaluation_results/       current WER, child-level stats, and POS error analysis
evaluation_history/       archived evaluation outputs
```

### Linguistic error-type analysis

Stage 6 (`scripts/run_analysis.py`) also runs a context-aware spaCy POS error
analysis when `error_analysis.enabled` is `true` in `configs/baseline.yaml`,
writing CSV/JSON/TXT outputs under `evaluation_results/analysis/error_analysis/`.
Pre-tokenized `Doc` input preserves 1-to-1 alignment with `evaluate.align()` and
reconciles `S`/`D`/`I` totals against `metrics.json`. To install the model
locally or run the analysis standalone:

```bash
python -m spacy download en_core_web_sm
python scripts/analyze_errors.py --linguistic
```

## Workflow

```mermaid
flowchart TD
    A["data/media/*.mp3<br/>+ media_download_report.csv (finalized)"] --> B[1. build_reference_map.py<br/>Import references unchanged]
    B --> C[2. generate_nbest.py<br/>Whisper greedy baseline + sampled alternatives]
    B --> D[3. build_gensec_dataset.py]
    C --> D
    D --> E[4. train.py<br/>fine-tune FLAN-T5, then infer]
    E --> F[5. evaluate.py<br/>WER: 1-best vs corrected]
    F --> G[6. run_analysis.py<br/>paired gains and corpus-adjusted comparison]
    G --> H[7. generate_figures.py<br/>publication figures]
    H --> I[figure/*.png]
```

| Stage | Script | Produces |
|---|---|---|
| 1 | `build_reference_map.py` | `data/utterance_id_to_reference.json` |
| 2 | `generate_nbest.py` | `data/utterance_id_to_nbest_greedy_sample10.json`, `data/utterance_id_to_whisper_samples.json` |
| 3 | `build_gensec_dataset.py` | `data/processed_gensec.json`, `data/dropped_gensec.json` |
| 4 | `train.py` | `data/splits/*.csv`, `data/predictions/test_predictions_<mode>.csv` |
| 5 | `evaluate.py` | `evaluation_results/wer_report.txt`, `metrics.json` |
| 6 | `run_analysis.py` | `evaluation_results/analysis/per_child_wer.csv`, `statistical_report.txt`, `statistical_metrics.json` |
| 7 | `scripts/generate_figures.py` | Publication figures and raw-sample coverage reports in `figure/` |

The seven stages write the current WER report, metrics, child-level analysis,
configuration, and figures to the paths shown above.

## Prediction handling

There was one until 2026-09-08: it collapsed repeated phrases out of the
predictions, because the first working run looped a phrase until the length
limit and emitted 110,711 insertions. `no_repeat_ngram_size` and
`repetition_penalty` now block that at generation time, and they work - no
prediction in that historical run repeated a word more than three times, and
none ran past 60 words.

With the artifact gone, the only thing left for the stage to match was real
child speech. It rewrote 93 of 27,412 predictions (0.34%): 15 improved, 61 got
worse, for a net +96 word errors. Every harmful edit was the same shape -
`up up up flew the kites`, `and and and make it`, `no no no` - emphatic and
disfluent repetition that the corrector had already transcribed correctly.
Run over the ground-truth references themselves, the cleaner corrupted 271 of
them (1%). A stage that damages 1% of correct human transcripts cannot pay for
itself at a 0.34% intervention rate, so it was deleted rather than tuned.

Current evaluation scores the raw FLAN text after whitespace cleanup. The
decoder allows up to 1.5 times the longest hypothesis's token count in each
batch, capped at `max_target_length` (128 by default). Whisper 1-best is scored
with the same text normalization.

## The data

Audio clips and reference transcripts come from the sibling
`asr-dataset-pipelines` project. This repository only reads that directory; it
does not download or cut audio. Everything reads from the clips it prepared:

```text
<media_dir>/<corpus>/<group>/<child_id>/<hash>_<start_ms>_<end_ms>_<n>.mp3
```

The clip's filename stem is the utterance id throughout. `scripts/config.py`
uses the local copy when it exists and the HPC copy otherwise, so the same code
runs in both places. The label file `media_download_report.csv` is read from the
root of whichever media directory is in use, so audio and transcripts can never
come from two different copies of the dataset. The path is resolved in
`configs/baseline.yaml`.

## Stage 1 exists because the labels need reconciling

`media_download_report.csv` is a download log, not a label file:

- most of its rows describe utterances that were never cut into a clip
- some clips on disk have no row at all, and so no transcript
- the transcripts it does carry are raw CHILDES CHAT markup, e.g.
  `well I can't put [/] put some xxx in a cup . [+ PI]`

Scoring Whisper against that markup would count annotation symbols as word
errors. Stage 1 reconciles all of it once and prints what it lost, so the
training target and the scoring reference can never drift apart.

`data/processed/all_utterances_clean.csv` upstream has cleaner text, but it has
no timestamp columns and so cannot be joined back to clip filenames. The report
CSV is the only artifact carrying the clip-to-text link.

## ASR baseline and correction candidates

Stage 2 uses greedy decoding for the ASR baseline and puts it first in the
GenSEC input when nonempty. It also draws 10 transcripts at temperature 0.8.
After scoring normalization, it keeps the first four distinct, nonempty
alternatives in decoder output order, skipping copies of the baseline.
The new n-best cache can be rebuilt from compatible raw sample pools.
Clips without a saved pool need to be decoded again.

Stage 2 also checkpoints `data/utterance_id_to_whisper_samples.json` for analysis.
Each utterance ID maps to `greedy_text` (the cleaned baseline) and `sampled_texts`
(all 10 decoded samples in generation order, including duplicates and empty
strings, before text cleaning or deduplication). Special model tokens are omitted
by the decoder. The sample count follows `asr_sample_pool_size` if changed.
Its adjacent `.signature.json` records the decoding settings. The existing n-best
schema and correction inputs are unchanged. Cached clips decoded before this
logging was added remain cached and have no raw-sample entry; stage 2 reports
that coverage gap. Their discarded samples cannot be reconstructed from n-best.

Stage 2 upgrades older signatures missing `asr_batch_size` when all other decoding
settings match and the current batch size is 4, the historical recorded setting.
This preserves both Whisper caches. If a legacy cache was generated with a batch
size override, archive it before rerunning; its signature cannot identify that
override. Recorded batch-size changes and other decoding changes remain fatal.

The useful-diversity checks are the number of distinct candidates and the
oracle n-best WER, not the kept/dropped ratio: single-candidate utterances are
still included for training.

## Clips that get skipped

Stage 2 skips clips outside `[min_clip_seconds, max_clip_seconds]` and says how
many. Whisper only sees the first 30 seconds of audio, so a handful of
session-length files would otherwise be scored against a transcript the model
never had a chance to produce.

## Configuration

Everything tunable lives in `configs/baseline.yaml` — paths, decoding settings,
hyperparameters. Nothing is hardcoded in the scripts.

FLAN-T5 trains for up to 10 epochs, with early stopping after two validation
evaluations without improvement. The checkpoint with the lowest validation loss
is used for inference. Set the epoch ceiling with `num_train_epochs` in
`configs/baseline.yaml`; changing it invalidates cached training and predictions.

FLAN-T5 inference uses the utterance's hypotheses with no in-context examples.

## Outputs

| File | Contents |
|---|---|
| `evaluation_results/wer_report.txt` | WER table for 1-best vs corrected, plus the worst utterances |
| `evaluation_results/metrics.json` | The same numbers, machine-readable |
| `evaluation_results/analysis/` | Unfiltered counts, per-child WER, paired tests and corpus-adjusted results |
| `figure/figure_4_wer_by_reference_length.png` | Grayscale reference-length WER figure, exported as a 600-dpi PNG |
| `figure/figure_5_word_errors_by_type.png` | Stacked substitution, deletion, and insertion counts, exported as a 600-dpi PNG |
| `figure/figure_6_wer_change_by_corpus.png` | Pooled WER reductions by corpus with test child and utterance counts, as a 600-dpi PNG |
| `figure/figure_7_unique_hypotheses_histogram.png` | Utterances by number of distinct transcripts among the ten raw Whisper samples |
| `figure/unique_hypotheses_counts.json` | The exact histogram counts and number of included utterances |
| `evaluation_results/config_used.yaml` | The settings that produced them |
| `evaluation_history/<timestamp>/` | The previous run, archived automatically |
| `data/dropped_gensec.json` | Every dropped utterance and why |

## Running one stage on its own

Normal use is the single entry point. Each script also runs standalone against
the same config, for debugging:

```bash
python scripts/build_reference_map.py
python scripts/build_gensec_dataset.py
python scripts/evaluate.py
python scripts/run_analysis.py
python scripts/generate_figures.py
```

## Replaying the statistical analysis

Run `python scripts/evaluate.py` once against the saved predictions, candidate
pool and metadata, then `python scripts/run_analysis.py`. Standalone runs write
to the configured results directory without archiving it. Keep a separate copy
of older results. Existing `anova_*` files describe the historical mixed model.
Use `python scripts/run_analysis.py` in place of the retired `per_child_wer.py`
and `run_anova.py` commands. Read the new `statistical_*` files for current
inference. Run `python scripts/analyze_errors.py` for a separate word-level
error diagnostic.

Stage 5 scores all test children and writes `analysis/child_error_totals.csv`.
Its paired bootstrap samples whole children with replacement and pools their
error and word counts. The default 10,000 draws give percentile intervals for
each system's WER and absolute and relative improvements, overall and within
each group. The TD minus LT relative-reduction gap is descriptive. The old
utterance-level p-value and significance verdict have been retired.

Stage 6 gives each eligible child equal weight. Gain is Whisper WER minus
GenSEC WER. The paired tests report marginal t intervals and Cohen's dz.
Holm adjustment covers the LT and TD tests together. For differential benefit,
Stage 6 reports **LT minus TD absolute gain** in percentage points. The primary
model regresses gain on group and corpus indicators with HC3 standard errors
and residual t degrees of freedom. Only corpora containing both groups inform
the estimate. Interpret it as an observational comparison within those corpora.

The full-sample Welch contrast, per-corpus Welch tests (a separate Holm family),
equal-corpus weighting, within-corpus studentized permutation and eligibility
checks show how the result depends on the sample and assumptions. See
`population_summary.csv`, `group_summary.csv`, `corpus_comparisons.csv` and
`threshold_sensitivity.csv` under `evaluation_results/analysis/`. CSV and JSON
rates are fractions. Unavailable inference is accompanied by a reason.

The `analysis` section in `configs/baseline.yaml` controls alpha (0.05), the
five-utterance minimum, thresholds (1, 5, 10), TD reference and resampling
counts (20,000 permutations). The project seed controls independent streams.
Changing thresholds or permutation count only requires Stage 6. Rerun Stage 5
after changes to scoring inputs, scorer, bootstrap count, seed or alpha.
Stage 6 checks the input and totals fingerprints. Analysis settings do not
change the training or inference cache signatures.

## How the test set is held out

All recordings of one child stay together. The held-out test split is stratified
by LT/TD; the 10% validation split is sampled by child within group and corpus.
Training, validation, and testing use different canonical child IDs. The
splitter checks that no child or source transcript crosses a boundary.

Stage 4 writes `train_split.csv`, `validation_split.csv`, and `test_split.csv`
under `data/splits/`. The training CSV contains the rows used for optimization.
Older correction checkpoints and predictions lack partition fingerprints and
are rebuilt on the next full run. The Whisper cache is reusable.

## What this does not do

Left out to keep the first result interpretable:

- **No reranking or ensembling** across multiple ASR models.
- **No hyperparameter search.** One fine-tune at the config's settings.
- **No audio acquisition.** That is `asr-dataset-pipelines`' job; this reads a
  directory.
- **No metrics beyond WER and exact match.** No CER, BLEU, or semantic scoring.

## Plan

[PLAN.md](PLAN.md) records the design, what was borrowed from the earlier
`child-whispr-annotation` and `Ecolang/Pose` work, and the open questions.


## Ground-truth boundary

`asr-dataset-pipelines/data/media/media_download_report.csv` is the authoritative
handoff. Its `utterance` column is final cleaned ground truth, `raw_utterance`
preserves CHAT source text, and `audio_path` links a clip relative to the media
folder. Only rows with nonempty cleaned utterances and audio paths are imported.
The alignment filter excludes clips under 0.5 seconds and references above four
words per second
before Whisper runs. The upstream manifest, stage 1 import, and stage 3
dataset builder all check alignment. Reasons and group/corpus counts are saved
in `data/reference_alignment_exclusions.json`,
`data/reference_alignment_drops.json`, and
`data/alignment_exclusions.json`. These are screening rules, not proof of
annotation error for every excluded row. Ground truth is copied
unchanged through dataset construction, training, and WER evaluation; only model
outputs are normalized locally. Old raw-only reports fail with an explicit
instruction to run the upstream ground-truth finalizer. Whisper processes only
paired clips, never orphan audio discovered through a folder scan.

Prediction CSVs are read as literal strings: words such as `NA`, `null`, and
`nan`, numeric-looking transcripts, case, and spacing are preserved in the human
reference. Training reads targets directly from JSON without automatic type
inference. Blank-reference checks validate or skip records; they do not rewrite
the text. WER tokenizes finalized references directly and normalizes predictions
with `normalize_prediction_for_scoring` only.

The methodology version and processed-data fingerprint invalidate stale training
and prediction caches. Existing published counts/results describe the earlier
pipeline; regenerate downstream datasets and results before reporting new ones.
Audio files and existing decoding of eligible clips can be reused.
Consult `evaluation_history/` for archived runs. Stage 6 determines shared
corpora from eligible test children at each threshold.

## Publication figures

Stage 7 and the standalone command `python scripts/generate_figures.py` use the
same runner. Each figure has a source module in `scripts/figures/`. The runner
writes to the configured `figure_dir` and can use saved outputs without running
training or inference.

Figures 1 and 3 render the pipeline and Whisper decoding diagrams. Figure 2
reproduces the upstream dataset selection counts from the existing manuscript
figure. The current upstream stage summary does not contain every historical
filter count, so the Figure 2 module records those counts as a snapshot.

The runner reads `evaluation_results/metrics.json` once and saves three PNGs in
`figure/`: `figure_4_wer_by_reference_length.png`, `figure_5_word_errors_by_type.png`, and
`figure_6_wer_change_by_corpus.png`. It also saves `figure_7_unique_hypotheses_histogram.png`
when every decoded clip has a complete raw Whisper sample pool.
The histogram counts distinct normalized transcripts among the ten raw sampled
Whisper outputs for every decoded utterance. It excludes the separate greedy
transcript and requires complete raw pools so old partial caches cannot produce
a misleading figure. Exact bar counts are saved beside it as
`unique_hypotheses_counts.json`. When raw samples are incomplete, stage 7 skips
this histogram, removes any stale copy, and records coverage in
`unique_hypotheses_status.json`; WER figures and the pipeline still complete.
The reference-length figure uses `by_reference_length`. Evaluation computes these
pooled WERs once for both the text report and the figure, so the plotted values
and sample sizes stay aligned. Rerun evaluation first when using older metrics
that lack this breakdown.

Evaluation plots use serif type and grayscale styling. The stacked error chart labels
substitutions, deletions, and insertions within each bar and prints the total
word errors at its end. Counts and reference denominators are validated before
plotting. Figure numbers, titles, and notes
belong in the Word manuscript and are omitted from the image. The horizontal
axis expands when WER exceeds 100%. The `figure/` folder is included in Git.

The corpus chart reads `by_corpus` from the metrics file, pools word errors
and reference words within each corpus, and includes all evaluated children
without the five-utterance floor used by the child-level statistical analysis.
Positive bars indicate lower WER after correction; negative bars indicate higher
WER. Labels show unique test children and test utterances. These are descriptive
corpus comparisons, not tests of differences between corpora.

### Reference import Sankey

Figure 8 writes `figure_8_reference_import_flow.png` from
`data/reference_import_counts.json`, written by the reference import stage.
The figure starts at the upstream media report and ends at the audio/reference
pairs accepted by this pipeline. The runner reports a skip when older saved
outputs lack the audit.
