# DECODE-TS: Testing & Evaluation Framework Notes

Concise overview of the repository structure, pipeline scripts, and evaluation framework for supervisor discussion.

---

## 1. High-Level Repository Structure

* [`configs.yaml`](file:///home/zemaria2000/projects/phd_code/decode_ts/configs.yaml): Central configuration file defining folder paths, default hyperparameters, Optuna HPO budgets, and synthetic dataset sizes.
* [`src/decode_ts/`](file:///home/zemaria2000/projects/phd_code/decode_ts/src/decode_ts): Core installable package (preprocessing, sparse autoencoders, ESS/Sobol sampling, explanation module, tree-based spline segmentation, Optuna HPO classes, metrics).
* [`scripts/`](file:///home/zemaria2000/projects/phd_code/decode_ts/scripts): Execution and evaluation pipelines (detailed below).
* [`notebooks/`](file:///home/zemaria2000/projects/phd_code/decode_ts/notebooks): Post-processing and cross-seed aggregation notebooks (`00_baseline_performance` through `05_parameteric_tests`).
* **Artefact Storage** (`<folder>/<dataset>/seed_<seed>/`):
  * `datasets/`: Raw UCR 2018 archive + `DataSummary.xlsx`.
  * `data/`: Preprocessed `.npz` splits and encoded synthetic sets (`ess_opt`, `ess_fit`, `sobol`).
  * `models/`: Fitted black-boxes (`.joblib`), autoencoders (`.keras`), and DECODE-TS explanation models.
  * `optimisations/`: Optuna trial histories and best hyperparameters (`autoencoders`, `exp_module`, `spline_opt`).
  * `results/`: Baseline metrics, group predictions, prototype representations, and evaluation CSVs.

---

## 2. Dataset & Experimental Setup (`scripts/_define_datasets.py`)

* **Script**: [`_define_datasets.py`](file:///home/zemaria2000/projects/phd_code/decode_ts/scripts/_define_datasets.py)
* **Selection Criteria** (from UCR archive):
  1. Fixed length (no variable-length series) and `Length <= 500`.
  2. Number of classes `<= 5`.
  3. Total samples between `100` and `100,000`.
  4. Plus custom `SparkTests` dataset $\rightarrow$ **46 datasets total** (saved in [`data/final_datasets.yaml`](file:///home/zemaria2000/projects/phd_code/decode_ts/data/final_datasets.yaml)).
* **Multi-Seed Design**: Experiments run across multiple random seeds (e.g., `29, 43, 61, 79, 97` in [`run_framework_pipeline.sh`](file:///home/zemaria2000/projects/phd_code/decode_ts/run_framework_pipeline.sh)). Each script runs per-seed; aggregation across seeds happens in the analysis notebooks.
* **Black-Box Models Tested** (6 classifiers):
  * `rocket` (MiniRocket), `stsf` (Supervised Time Series Forest), `logreg` (Logistic Regression), `gaussian` (Gaussian Naive Bayes), `dt` (Decision Tree, max depth 3), `svm` (Linear SVC).

---

## 3. Main Execution Pipeline (`scripts/run_framework/`)

All scripts accept `-s <seed>`, `-d <dataset(s)|all>`, and (where applicable) `-m <model(s)|all>`:

1. **[`01_pre_process.py`](file:///home/zemaria2000/projects/phd_code/decode_ts/scripts/run_framework/01_pre_process.py) — Data Preprocessing**
   * Merges original UCR train/test splits, replaces NaNs, label-encodes targets, applies per-series z-normalisation, and performs a stratified 80/20 train/test split per seed.
2. **[`02_baseline_fitting.py`](file:///home/zemaria2000/projects/phd_code/decode_ts/scripts/run_framework/02_baseline_fitting.py) — Black-Box Training & Benchmarking**
   * Fits all 6 black-box classifiers on `trainX` and evaluates them on `testX` using Accuracy, F1 (weighted), Precision, Recall, and **MCC** (Matthews Correlation Coefficient).
3. **[`03_ae_opt.py`](file:///home/zemaria2000/projects/phd_code/decode_ts/scripts/run_framework/03_ae_opt.py) — Sparse Autoencoder HPO & Fitting**
   * Runs Optuna (`AEOpt`) to minimise reconstruction MSE on `testX` (tuning hidden layer depths/widths, activation, dropout, L2 reg, learning rate, batch size; fixed 5D latent space `latent_dim = 5`).
   * Fits the best sparse autoencoder on the full dataset `X` and saves `autoencoder.keras` (auxiliary [`_fit_ae.py`](file:///home/zemaria2000/projects/phd_code/decode_ts/scripts/_fit_ae.py) can refit from saved params).
4. **[`04_expanded_set_gen.py`](file:///home/zemaria2000/projects/phd_code/decode_ts/scripts/run_framework/04_expanded_set_gen.py) — Latent Space Expansion (Synthetic Data)**
   * Encodes `X` into the 5D latent space and generates **three distinct synthetic sets**:
     * `ess_opt`: Empty Space Search (ESS) set using `seed + 1` — smaller set used strictly for DECODE-TS hyperparameter optimisation.
     * `ess_fit`: ESS set using `seed` — larger set used to fit the final prototype groups.
     * `sobol`: Quasi-random Sobol sequence set — used as an unseen synthetic test set with broad latent coverage.
5. **[`05_decode_ts_opt.py`](file:///home/zemaria2000/projects/phd_code/decode_ts/scripts/run_framework/05_decode_ts_opt.py) — Explanation Module HPO**
   * Selects the **best-performing black-box model** (by MCC from step 02) for the dataset.
   * Uses `ess_opt` to tune DECODE-TS hyperparameters via Optuna (`DecodeTSOpt`):
     * *Discretisation*: `y_grid` (15–35), `chain_code_deg` (5°–45°).
     * *KNN Boundary Detection*: `n_neighbors` (5–31), `knn_metric` (Euclidean/Manhattan).
     * *Path Selection (Diverse Viterbi)*: `w_dist_top_path`, `penalty`, `top_path_metric`.
     * *Sample Grouping*: `group_metric`, `w_dist_group`.
   * **Objective**: Maximises the mean **Silhouette Score** across discovered prototype groups (penalising single-group `-0.5` or single-sample group `-1.0` degenerate solutions).
6. **[`06_create_proto_groups.py`](file:///home/zemaria2000/projects/phd_code/decode_ts/scripts/run_framework/06_create_proto_groups.py) — Fitting Prototype Groups**
   * Decodes `ess_fit`, labels it with each black-box model, finds KNN boundary/pure-class regions (`identify_boundary_samples`), and runs `fit()` to extract diverse Viterbi base paths and form prototype groups. Saves `decode_ts_model.joblib`.
7. **[`07_test_proto_groups.py`](file:///home/zemaria2000/projects/phd_code/decode_ts/scripts/run_framework/07_test_proto_groups.py) — Assigning Data to Prototype Groups**
   * Uses `predict()` to assign samples from **3 datasets** into the fitted prototype groups per black-box model:
     1. `ess_fit` (training synthetic set — used next to fit splines)
     2. `sobol` (unseen synthetic test set)
     3. `real` (`real_testX` — unseen real test set)
8. **[`08_spline_opt.py`](file:///home/zemaria2000/projects/phd_code/decode_ts/scripts/run_framework/08_spline_opt.py) — Spline Hyperparameter Optimisation**
   * On the `ess_fit` group assignments, runs Optuna (`OptimiseSplines`) per prototype group to minimise MAE between the piecewise-polynomial spline and the group's samples.
   * Tunes RDP tree segmentation (`max_depth`, `min_segment_len`, `min_diff`) and polynomial fitting (`max_degree`, `perf_criterium`, `comp_criterium`, `comp_penalty_term`).
9. **[`09_build_group_prototype_representations.py`](file:///home/zemaria2000/projects/phd_code/decode_ts/scripts/run_framework/09_build_group_prototype_representations.py) — Building Prototype Benchmarks**
   * For both test sets (`real` and `sobol`), builds **5 competing prototype representations** per group to benchmark the spline against:
     1. **Spline** (optimised piecewise-polynomial `SplineSegment`)
     2. **Mean** (pointwise average of group samples)
     3. **Median** (pointwise median of group samples)
     4. **Medoid** (actual sample minimising pairwise Manhattan distance, accelerated via Numba)
     5. **Random** (random sample drawn from the group)

---

## 4. Evaluation Framework (`scripts/evaluate_framework/`)

The evaluation framework tests three core research questions on unseen data (per seed, separated by `real` and `sobol` test sets):

### Test 1: Autoencoder Reconstruction & Fidelity ([`01_ae_reconstruction.py`](file:///home/zemaria2000/projects/phd_code/decode_ts/scripts/evaluate_framework/01_ae_reconstruction.py))
* **Goal**: Verify that the 5D sparse autoencoder preserves both signal shape and black-box decision behaviour on `testX`.
* **Metrics**:
  * *Signal Reconstruction*: MAE, MSE, RMSE, $R^2$ between `testX` and `reconstructed_testX`.
  * *Classifier Preservation*:
    * **Fidelity**: $\frac{1}{N}\sum \mathbb{I}(f_{BB}(\hat{X}) == f_{BB}(X))$ — does the black-box predict the same label on the reconstructed series as on the original series? (Computed per dataset and pooled across all datasets).
    * **Correctness**: Accuracy of $f_{BB}(\hat{X})$ against ground-truth `testY`.

### Test 2: Prototype Group Specificity ([`02_group_specificity.py`](file:///home/zemaria2000/projects/phd_code/decode_ts/scripts/evaluate_framework/02_group_specificity.py))
* **Goal**: Assess whether a group's prototype representation truly captures a distinct, cohesive pattern compared to other samples (evaluated on both `real` and `sobol` test sets, focusing on single-class regions `(C,)` across all 5 representation types).
* **3 Distance Scenarios** (using MAE, MSE, RMSE, sMAPE — avg, min, max):
  1. **Direct**: Distance between a prototype representation and **its own group's samples** (should be *low*).
  2. **Inner-class**: Distance between a prototype representation and **other samples of the same class** outside its group (tests intra-class sub-pattern specificity; should be *higher than Direct*).
  3. **Different-class (Outer)**: Distance between a prototype representation and **samples of other classes** (tests inter-class separation; should be *highest*).
* **Aggregation**: Saves raw group metrics, sample-weighted averages per class combo, and sample-weighted overall averages.

### Test 3: Prediction Preservation ([`03_prediction_preservation.py`](file:///home/zemaria2000/projects/phd_code/decode_ts/scripts/evaluate_framework/03_prediction_preservation.py))
* **Goal**: Test whether feeding the simplified prototype representation itself into the black-box classifier yields the same class label as the group it represents ($f_{BB}(\text{prototype}) == c_{\text{group}}$).
* **Comparison**: Benchmarks **Spline vs. Mean, Median, Medoid, Random** on both `real` and `sobol` test sets.
* **Metrics**: Per-dataset accuracy and global **pooled accuracy** (`n_correct_preds / n_total_preds`) per `(model, representation_type, data_type)`.

---

## 5. Auxiliary & Parametric Study Scripts

* **[`scripts/processing_times_ess/processing_times_ess.py`](file:///home/zemaria2000/projects/phd_code/decode_ts/scripts/processing_times_ess/processing_times_ess.py) — ESS Parametric Study**
  * Benchmarks Empty Space Search (ESS) across latent dimensions `dim = 2..8` and sample sizes `100..250,000` over 5 seeds.
  * Measures **grid coverage** (on a 10-bin grid) vs. **processing time**, justifying the choice of `latent_dim = 5` and the synthetic dataset sizes in `configs.yaml` (`ess_opt`, `ess_fit`, `sobol_test`).
* **[`scripts/others/test_2d.py`](file:///home/zemaria2000/projects/phd_code/decode_ts/scripts/others/test_2d.py) — 2D Latent Space Visual Sanity Check**
  * Runs the full pipeline end-to-end on a single dataset (`italypowerdemand`, `rocket`) with `latent_dim = 2` and generates scatter plots of the encoded space, ESS expansion, KNN boundary samples, and final spline prototypes (`figures/2d_test/`).
* **[`scripts/others/plot_prototype_representations.py`](file:///home/zemaria2000/projects/phd_code/decode_ts/scripts/others/plot_prototype_representations.py)**
  * Visualises AE reconstructions alongside prototype group samples and their fitted representation paths (`spline`, `mean`, `median`, `medoid`, `random`).
* **[`scripts/others/tree_rep.py`](file:///home/zemaria2000/projects/phd_code/decode_ts/scripts/others/tree_rep.py)**
  * Standalone script to test and plot the recursive RDP tree segmentation and polynomial spline fitting (`SplineSegment`).
* **[`scripts/_clear_folders.py`](file:///home/zemaria2000/projects/phd_code/decode_ts/scripts/_clear_folders.py)**
  * Utility to clean generated folders (`models`, `results`, `optimisations`, etc.) while protecting `datasets`, `scripts`, `notebooks`, `src`, and dataset YAML definitions.
