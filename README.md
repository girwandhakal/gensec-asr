# gensec-asr

Generative speech error correction (GenSEC) for child-speech ASR. Whisper generates a greedy baseline plus sampled alternative transcripts per utterance, and a fine-tuned FLAN-T5 model selects/generates a corrected transcript from those candidates.

![Pipeline Overview](figure/figure_1_pipeline_overview.png)

## Headline Results

Evaluated on **14,932** held-out utterances from **102 children** (23 late talkers [LT], 79 typically developing [TD]), with 95% child-cluster bootstrap CIs (10,000 draws):

| System | WER | Exact Match | S | D | I | Relative Δ WER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Whisper 1-best | 40.56% | 18.54% | 18,918 | 7,696 | 5,345 | — |
| **Whisper + FLAN-T5 (GenSEC)** | **35.07%** | **31.42%** | 15,990 | 5,853 | 5,787 | **-13.55%** `[10.12, 17.29]%` |
| Oracle n-best | 33.54% | 24.03% | 16,086 | 6,800 | 3,538 | -17.32% |

| Group | Children | Utterances | Whisper WER | GenSEC WER | Absolute Gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| LT | 23 | 1,665 | 52.95% | 45.90% | 7.06 pp |
| TD | 79 | 13,267 | 38.69% | 33.43% | 5.26 pp |

## Visuals

### Whisper Decoding & Correction Input
![Whisper Decoding](figure/figure_3_whisper_decoding.png)

### WER Change by Corpus
Positive bars indicate lower WER after correction across all evaluated children.
![WER Change by Corpus](figure/figure_4_wer_change_by_corpus.png)

### Word Errors by Type
![Word Errors by Type](figure/figure_5_word_errors_by_type.png)

### WER by Reference Length
![WER by Reference Length](figure/figure_6_wer_by_reference_length.png)

### Candidate Diversity (10 Raw Whisper Samples)
![Unique Hypotheses Histogram](figure/figure_7_unique_hypotheses_histogram.png)

<details>
<summary><strong>Data selection & reference import flow diagrams</strong></summary>

#### Upstream Dataset Selection Snapshot
![Dataset Selection Flow](figure/figure_2_dataset_selection_flow.png)

#### Reference Import Flow
![Reference Import Flow](figure/figure_8_reference_import_flow.png)

</details>

## Reproduce the Pipeline

### 1. Prepare upstream data
This repository does not download or segment audio. It reads finalized audio clips and transcripts produced by the sibling `asr-dataset-pipelines` repository:

```text
<media_dir>/
├── media_download_report.csv
└── <corpus>/<group>/<child_id>/<hash>_<start_ms>_<end_ms>_<n>.mp3
```

`configs/baseline.yaml` resolves `local_media_dir` (`../asr-dataset-pipelines/data/media`) when present and falls back to `hpc_media_dir`.

### 2. Set up the environment
`bash_scripts/train.sh` creates and verifies `gensec_env` automatically on first run. To create it manually:

```bash
conda env create -f envs/gensec_env.yml
conda activate gensec_env
python -m spacy download en_core_web_sm
```

### 3. Review configuration
All paths, pinned model revisions, decoding parameters, and training hyperparameters live in [`configs/baseline.yaml`](configs/baseline.yaml):

| Setting | Default |
| --- | --- |
| ASR model | `rishabhjain16/whisper_medium_to_myst55h` (`2aab8f5f`) |
| Correction model | `google/flan-t5-base` (`7bcac572`) |
| Candidate pool | 1 greedy + 10 sampled (`temp=0.8`, up to 5 distinct kept) |
| Training | 10 epochs max, early stopping, `lr=5e-5`, `batch_size=64`, `seed=42` |
| Decoding / eval | `num_beams=10`, `max_target_length=128`, deterministic flags |
| Splits | 20% test, 10% validation (child-isolated, stratified by LT/TD) |

### 4. Run the full pipeline (HPC / Slurm)
Submit a single job. Progress and errors are logged to `training.txt`.

```bash
sbatch bash_scripts/train.sh
```

Resubmitting after a walltime limit or crash safely resumes from signed Whisper caches and compatible FLAN-T5 epoch checkpoints.

**Optional — Compare Whisper Medium vs. Pasketti Word (`drivendata/pasketti-word`):**
```bash
# Startup container & GPU check (requires Apptainer/Singularity with --fakeroot)
sbatch --time=00:30:00 --output='startup-%j.log' --error='startup-%j.log' \
  bash_scripts/train.sh both --check

# Full comparison (writes evaluation_results/comparison.csv)
sbatch bash_scripts/train.sh both
```

> **Note:** Pasketti's published training corpora include some evaluation corpora (e.g., ENNI, Ellis Weismer). Verify speaker/recording overlap before interpreting comparisons as zero-shot generalization.

### 5. Run individual stages locally
After generating or restoring cached artifacts in `data/`, you can replay individual stages against `configs/baseline.yaml`:

```bash
python scripts/build_reference_map.py    # Stage 1: Import & validate references
python scripts/build_gensec_dataset.py   # Stage 3: Build correction examples
python scripts/evaluate.py               # Stage 5: WER + child-cluster bootstrap
python scripts/run_analysis.py           # Stage 6: Paired tests, corpus-adjusted contrast & POS errors
python scripts/generate_figures.py       # Stage 7: Regenerate figures in figure/
```

Standalone linguistic error-type analysis:
```bash
python scripts/analyze_errors.py --linguistic
```

## Pipeline Stages

| Stage | Script | Output |
| ---: | --- | --- |
| 1 | `scripts/build_reference_map.py` | `data/utterance_id_to_reference.json`, `reference_import_counts.json` |
| 2 | `scripts/generate_nbest.py` | `data/utterance_id_to_nbest_*.json`, `utterance_id_to_whisper_samples.json` |
| 3 | `scripts/build_gensec_dataset.py` | `data/processed_gensec.json`, `dropped_gensec.json` |
| 4 | `scripts/train.py` | `data/splits/*.csv`, `data/predictions/test_predictions_*.csv` |
| 5 | `scripts/evaluate.py` | `evaluation_results/wer_report.txt`, `metrics.json` |
| 6 | `scripts/run_analysis.py` | `evaluation_results/analysis/*` (child stats + spaCy POS errors) |
| 7 | `scripts/generate_figures.py` | `figure/*.png`, `unique_hypotheses_counts.json` |

## Repository Layout

```text
bash_scripts/train.sh     Single Slurm entry point
configs/baseline.yaml     All paths, models, and hyperparameters
envs/                     Conda spec, pinned requirements, Pasketti container def
scripts/                  Pipeline stages, figures/, statistical_analysis/, error_analysis/
tests/                    Unit and regression tests
figure/                   Publication figures committed to Git
evaluation_results/       Current WER, statistical reports, and POS error analysis
evaluation_history/       Archived previous runs (auto-saved)
docs/                     Specs, analysis plan, changelog
```

## Key Methodological Notes

- **Child-isolated splits:** All utterances from one child stay in a single split (`train`, `validation`, or `test`).
- **Immutable references:** Finalized human transcripts from `media_download_report.csv` are never rewritten; only model predictions are normalized for scoring.
- **Alignment screening:** Clips `< 0.5 s` or `> 30 s` and references `> 4 words/s` are excluded before Whisper decoding.
- **Deterministic & cached:** Fixed seeds, pinned model/library revisions, and artifact fingerprints prevent stale cache reuse when data or configs change.
- **Documentation:** See [`docs/ANALYSIS_PLAN.md`](docs/ANALYSIS_PLAN.md) and [`docs/changelog.md`](docs/changelog.md) for analysis details and dated changes.
