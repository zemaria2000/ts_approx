# DECODE-TS

**DECODE-TS** is a research framework (PhD work) for **prototype-based, model-agnostic explanations of black-box time-series classifiers**.

Given a trained classifier and a univariate time-series dataset, DECODE-TS:

1. learns a compact **latent space** of the data with a sparse autoencoder;
2. **expands** that latent space with synthetic samples (Empty Space Search / Sobol sampling) and labels them with the black-box model;
3. finds the **decision-boundary regions** between classes (KNN neighbourhood analysis);
4. in each boundary region, finds a small set of **diverse, highly probable "prototype paths"** (grid discretisation + diverse Viterbi decoding) and groups the samples around them;
5. summarises each group with an interpretable, low-complexity **piecewise-polynomial spline**.

The result is a small set of human-readable prototype shapes per class/boundary region that show *what the classifier "sees"*. These are evaluated for reconstruction quality, group specificity and **prediction preservation** (does the black-box still give a prototype the same label as its group?).

---

## Table of contents

- [Method overview](#method-overview)
- [Repository organisation](#repository-organisation)
- [The `decode_ts` package](#the-decode_ts-package)
- [Installation](#installation)
- [Data](#data)
- [Running the pipeline](#running-the-pipeline)
- [Evaluating the framework](#evaluating-the-framework)
- [Configuration](#configuration)
- [Outputs](#outputs)
- [Utilities and exploratory scripts](#utilities-and-exploratory-scripts)

---

## Method overview

```mermaid
flowchart TD
    A["UCR dataset"] --> B["01 Pre-processing<br/>z-norm, label encoding, stratified split"]
    B --> C["02 Black-box models<br/>MiniRocket, TSF, LogReg, GNB, DT, SVM"]
    B --> D["03 Sparse autoencoder<br/>Optuna HPO + final fit"]
    D --> E["04 Expanded latent sets<br/>ESS (opt / fit) + Sobol (test)"]
    C --> F
    E --> F["05 DECODE-TS HPO<br/>on ess_opt set"]
    F --> G["06 Prototype groups<br/>KNN boundary detection, discretisation,<br/>diverse Viterbi paths, sample grouping"]
    G --> H["07 Assign test data to groups<br/>ESS fit, Sobol test, real test"]
    H --> I["08 Spline HPO per group"]
    I --> J["09 Group representations<br/>spline vs. mean / median / medoid / random"]
    J --> K["Evaluation scripts + notebooks"]
```

**Main stages of the explanation module** ([explanation_module.py](src/decode_ts/explanation_module.py)):

| Stage | What it does | Main functions |
|---|---|---|
| Boundary detection | KNN in the latent space; a sample is a *boundary sample* if at least `min_proportion` of its neighbours belong to another class. Samples are grouped by the class combination in their neighbourhood (e.g. `(0, 1)`). | `identify_boundary_samples` |
| Discretisation | Decoded samples are mapped onto a value grid (`y_grid` bins) and encoded as **chain codes** (slope angles binned in `chain_code_deg` degrees). | `create_position_grid`, `assign_to_grid`, `create_chain_code_encoding` |
| Path selection | Per-timestep transition probabilities are estimated from the grid; a **diverse Viterbi** search returns the top-N probable paths, and a greedy step keeps the most diverse ones (trading off probability and distance, with knee detection). | `retrieve_path_probabilities`, `diverse_viterbi_paths`, `select_n_diverse_paths_greedy` |
| Grouping | Each sample is assigned to its closest base path (weighted mix of grid distance and chain-code distance); small groups are merged. | `sample_grouping`, `correct_groups` |
| Fit / predict | `fit` builds the prototype groups from the synthetic set; `predict` assigns new (synthetic or real) samples to existing groups. | `fit`, `predict` |

**Spline representation** ([tree_approx.py](src/decode_ts/tree_approx.py)): `SplineSegment` recursively splits a group (tree-based, using an RDP criterion) into segments, then fits a polynomial of optimal degree to each segment, penalising complexity.

---

## Repository organisation

```text
decode_ts/
├── configs.yaml                 # Central configuration (folders, default hyperparams, HPO budgets, synthetic set sizes)
├── pyproject.toml               # Installable package definition (src layout)
├── requirements.txt             # Pinned dependencies (Python 3.13)
├── run_framework_pipeline.sh    # Loop over seeds x datasets x pipeline scripts
├── run_small_tests.sh           # Quick run on a single dataset/seed (local, git-ignored)
│
├── src/decode_ts/               # Core library (see below)
│
├── scripts/
│   ├── run_framework/           # Numbered main pipeline (01 -> 09)
│   ├── evaluate_framework/      # Evaluation tests (01 -> 03)
│   ├── processing_times_ess/    # ESS coverage vs. processing time study
│   ├── others/                  # 2D sanity test, plotting, spline/tree tests
│   ├── _define_datasets.py      # Selects the final list of UCR datasets
│   ├── _fit_ae.py               # (Re)fit an autoencoder with stored hyperparams
│   └── _clear_folders.py        # Clean generated folders (models, results, ...)
│
├── notebooks/                   # Result analysis notebooks (00 -> 05)
│
├── datasets/                    # Raw UCR archive (git-ignored)
├── data/                        # Processed data + synthetic latent sets (git-ignored, except dataset lists)
├── models/                      # Fitted black-boxes, autoencoders, DECODE-TS models (git-ignored)
├── optimisations/               # Optuna results / best hyperparams (git-ignored)
├── results/                     # Metrics, predictions, representations (git-ignored)
├── figures/                     # Generated figures (git-ignored)
├── logs/                        # One log file per pipeline script
├── experiments/                 # Reserved for experiment outputs
└── others/                      # Scratch / exploratory scripts (git-ignored)
```

> [!NOTE]
> All generated artefacts are organised as `<folder>/<dataset>/seed_<seed>/...`, so that every run is reproducible and results from multiple seeds can be aggregated afterwards.

---

## The `decode_ts` package

Located in [`src/decode_ts`](src/decode_ts) (see also its own [README](src/decode_ts/README.md)).

| Module | Purpose |
|---|---|
| [`preprocessing.py`](src/decode_ts/preprocessing.py) | Common preprocessing for every dataset: NaN replacement, label encoding, per-series z-normalisation, stratified train/test split (indices stored in a compressed `.npz`). |
| [`nn.py`](src/decode_ts/nn.py) | Autoencoder builders (`ae`, `sparse_ae`, `gru_ae`, `vae`); only `sparse_ae` is currently used. Models expose `encoder` / `decoder` sub-layers. |
| [`ess_sampler.py`](src/decode_ts/ess_sampler.py) | Latent-space expansion: Empty Space Search sampling (`ess_sampling`) and quasi-random Sobol sampling (`sobol_sampling`). |
| [`explanation_module.py`](src/decode_ts/explanation_module.py) | Core DECODE-TS algorithm: boundary detection, discretisation, diverse Viterbi paths, grouping, `fit` / `predict`. |
| [`tree_approx.py`](src/decode_ts/tree_approx.py) | `SplineSegment`: tree/RDP segmentation + per-segment polynomial fitting to build spline prototypes. |
| [`metrics.py`](src/decode_ts/metrics.py) | Reconstruction, classification, XAI (fidelity) and spline metrics (MAE, MSE, RMSE, sMAPE, ...). |
| [`plotting.py`](src/decode_ts/plotting.py) | `Plots` class ensuring consistent style (palette, fonts) across figures. |
| [`utils.py`](src/decode_ts/utils.py) | Config loading, logging, seeding, data/model/hyperparameter loaders, CLI argument handling, black-box model zoo (`base_bb_models`), batched prediction, encode/decode helpers. |
| [`opt/ae.py`](src/decode_ts/opt/ae.py) | `AEOpt`: Optuna optimisation of the sparse autoencoder. |
| [`opt/exp_module.py`](src/decode_ts/opt/exp_module.py) | `DecodeTSOpt`: Optuna optimisation of the explanation module hyperparameters. |
| [`opt/spline_opt.py`](src/decode_ts/opt/spline_opt.py) | Spline hyperparameter optimisation per prototype group. |
| [`opt/poly_opt.py`](src/decode_ts/opt/poly_opt.py) | `PolyCreator`: polynomial-degree selection for a single segment. |

**Black-box models** (from `base_bb_models`): `rocket` (MiniRocket), `stsf` (Time Series Forest), `logreg`, `gaussian` (Naive Bayes), `dt` (depth-3 decision tree), `svm` (linear SVC).

---

## Installation

Requires **Python 3.13** (a CUDA-capable GPU is recommended for TensorFlow).

```bash
git clone https://github.com/zemaria2000/ts_approx.git decode_ts
cd decode_ts

python3.13 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .          # installs the decode_ts package from src/
```

> [!IMPORTANT]
> All scripts read `configs.yaml` and use **relative paths**, so they must be run **from the repository root**.

---

## Data

The framework uses the [UCR Time Series Classification Archive (2018)](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/).

1. Download and extract the archive so that each dataset sits in `datasets/datasets/<DatasetName>/<DatasetName>_{TRAIN,TEST}.tsv`, with the archive's `DataSummary.xlsx` at `datasets/DataSummary.xlsx`.
2. The datasets used in the experiments are listed (lower-case) in [`data/final_datasets.yaml`](data/final_datasets.yaml) — 46 fixed-length datasets, selected by [`scripts/_define_datasets.py`](scripts/_define_datasets.py) (selection info in `results/ds_definition/`).
3. [`data/final_datasets_name_mapping.yaml`](data/final_datasets_name_mapping.yaml) maps the lower-case names to the original UCR folder names.

The original TRAIN/TEST splits are merged and re-split (80/20, stratified) per seed during pre-processing.

---

## Running the pipeline

Every script in `scripts/run_framework/` shares the same CLI:

| Flag | Meaning | Default |
|---|---|---|
| `-s`, `--seed` | Random seed (required) | – |
| `-d`, `--dataset` | One or more dataset names from `final_datasets.yaml` | `all` |
| `-m`, `--model` | One or more black-box models (where applicable) | `all` |

Run the steps in order:

```bash
SEED=29
DS=meat

python scripts/run_framework/01_pre_process.py   -s $SEED -d $DS   # preprocess + split
python scripts/run_framework/02_baseline_fitting.py -s $SEED -d $DS # fit & test black-boxes
python scripts/run_framework/03_ae_opt.py        -s $SEED -d $DS   # AE HPO + final AE fit
python scripts/run_framework/04_expanded_set_gen.py -s $SEED -d $DS # ess_opt, ess_fit, sobol sets
python scripts/run_framework/05_decode_ts_opt.py -s $SEED -d $DS   # explanation-module HPO
python scripts/run_framework/06_create_proto_groups.py -s $SEED -d $DS  # build prototype groups
python scripts/run_framework/07_test_proto_groups.py   -s $SEED -d $DS  # assign data to groups
python scripts/run_framework/08_spline_opt.py    -s $SEED -d $DS   # spline HPO per group
python scripts/run_framework/09_build_group_prototype_representations.py -s $SEED -d $DS
```

| Step | Inputs | Main outputs |
|---|---|---|
| 01 | `datasets/` | `data/<ds>/seed_<s>/<ds>_data.npz` |
| 02 | processed data | `models/<ds>/seed_<s>/<model>.joblib`, `results/baseline_metrics/seed_<s>/metrics.csv` |
| 03 | processed data | `optimisations/autoencoders/...`, `models/.../autoencoder.keras`, `results/autoencoder_history/...` |
| 04 | AE + data | `data/<ds>/seed_<s>/{ess_opt,ess_fit,sobol}_encoded_dataset.npy` |
| 05 | `ess_opt` set, black-boxes | `optimisations/exp_module/...` |
| 06 | `ess_fit` set, black-boxes | `models/.../decode_ts/decode_ts_model.joblib`, `synth_boundary_samples_info.joblib` |
| 07 | DECODE-TS model, ESS/Sobol/real test sets | `results/decode_ts_predictions/...` |
| 08 | group predictions | `optimisations/spline_opt/.../spline_hyperparams.joblib` |
| 09 | groups + spline params | `results/prototype_representations/.../<data_type>_representations.joblib` |

For batch runs over several seeds and datasets, use (and adapt) [`run_framework_pipeline.sh`](run_framework_pipeline.sh) or [`run_small_tests.sh`](run_small_tests.sh).

---

## Evaluating the framework

Scripts in [`scripts/evaluate_framework`](scripts/evaluate_framework) compute per-seed metrics (aggregation across seeds is done in the notebooks):

| Script | Question answered |
|---|---|
| `01_ae_reconstruction.py` | How well does the autoencoder reconstruct the data (regression metrics), and do black-box predictions survive reconstruction (fidelity)? |
| `02_group_specificity.py` | Are prototypes close to their own group and far from other groups — compared against same-class and other-class samples? |
| `03_prediction_preservation.py` | Does the black-box assign each prototype representation (spline, mean, median, medoid, random) the same label as its group? |

**Notebooks** ([`notebooks/`](notebooks)):

| Notebook | Content |
|---|---|
| `00_baseline_performance` | Black-box classifier performance |
| `01_ae_reconstruction` | Autoencoder reconstruction analysis |
| `02_group_specificity` | Prototype group specificity |
| `03_prediction_preservation` | Prediction preservation of representations |
| `04_spline_vs_other_representations` | Spline vs. mean / median / medoid / random |
| `05_parameteric_tests` | ESS coverage vs. processing time vs. latent dimension |

---

## Configuration

[`configs.yaml`](configs.yaml) is the single source of configuration, loaded via `decode_ts.utils.load_configs()`:

| Section | Purpose |
|---|---|
| `folders` | Locations of datasets, data, models, results, logs, optimisations, figures |
| `encode_configs` | Default autoencoder architecture and training settings |
| `synth_dataset_configs` | Default synthetic dataset generation settings |
| `grouping_configs` | KNN boundary-detection settings (`n_neighbors`, `min_proportion`) |
| `explanation_configs` | Discretisation, path selection (Viterbi, diversity, knee detection) and grouping defaults |
| `spline_configs` | Segmentation (depth, min length, RDP) and polynomial fitting (degree, complexity penalty) defaults |
| `*_opt_configs` | Optuna budgets (`n_trials`, `patience`, epochs) for baselines, AE, explanation module and splines |
| `synth_ds_sizes` | Sizes of the `ess_opt`, `ess_fit` and `sobol_test` sets (chosen from the parametric tests) |

Default values are used as fallbacks; when optimisation results exist in `optimisations/`, the tuned hyperparameters are loaded instead.

---

## Outputs

| Folder | Content |
|---|---|
| `models/` | Fitted black-boxes (`*.joblib`), autoencoders (`autoencoder.keras`), DECODE-TS models |
| `optimisations/` | Optuna trial tables (`opt_results.csv`) and best hyperparameters (`hyperparams.yaml`, `*.joblib`) |
| `results/` | Baseline metrics, AE histories, group predictions, prototype representations, processing-time studies |
| `figures/` | Plots (e.g. 2D latent-space test, parametric tests) |
| `logs/` | Per-script logs (`01_pre_process.log`, ...) |

---

## Utilities and exploratory scripts

- [`scripts/others/test_2d.py`](scripts/others/test_2d.py) — runs the whole pipeline with a **2D latent space** for visual sanity checks (figures in `figures/2d_test/`).
- [`scripts/others/plot_prototype_representations.py`](scripts/others/plot_prototype_representations.py) — plots prototype representations in the original time-series space.
- [`scripts/others/tree_rep.py`](scripts/others/tree_rep.py) — quick test of the `SplineSegment` segmentation.
- [`scripts/processing_times_ess/processing_times_ess.py`](scripts/processing_times_ess/processing_times_ess.py) — ESS coverage / processing time as a function of latent dimension and set size.
- [`scripts/_clear_folders.py`](scripts/_clear_folders.py) — safely clears generated folders (protects `datasets`, `scripts`, `notebooks`, `src`).
