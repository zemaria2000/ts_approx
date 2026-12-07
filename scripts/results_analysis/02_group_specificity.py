# %%
from decode_ts.plotting import Plots
from decode_ts.utils import load_configs
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd
import numpy as np
plots = Plots()
from matplotlib.patches import Patch
from scipy.stats import friedmanchisquare, wilcoxon, rankdata
from statsmodels.stats.multitest import multipletests


#######################################################
################# BASE CONFIGURATIONS #################
#######################################################

# Configs
configs = load_configs()
# testing seeds
SEEDS = [5, 23, 47, 71, 97]
# model orders and renaming for plotting purposes
model_names = dict(
    rocket = 'MiniROCKET',
    stsf = 'STSF',
    logreg = 'LogReg',
    gaussian = 'GaussianNB',
    dt = 'DT',
    svm = 'SVM'
)
model_order = ['rocket', 'stsf', 'logreg', 'gaussian', 'dt', 'svm']
# figure path for the results
target_fig_path = os.path.join(configs.folders.figures, '02_group_specificity')
target_results_path = os.path.join(configs.folders.results, "post_processing", "02_group_specificity")
os.makedirs(target_fig_path, exist_ok = True)
os.makedirs(target_results_path, exist_ok = True)


#######################################################
#################### PLOT FUNCTIONS ###################
#######################################################

def plot_grouped_error_boxplots(df, palette, metric="mae",
                                model_names=None, model_order=None,
                                figsize=(12, 5), fontsize=12,
                                box_width=0.22, jitter=0.065,
                                point_size=18, point_alpha=0.65,
                                linewidth=1.2, hatch_linewidth=0.8,
                                seed=42):
    metric_labels = {
        "mae": "Average MAE",
        "mse": "Average MSE",
        "rmse": "Average RMSE",
        "smape": "Average SMAPE",
    }
    if metric not in metric_labels:
        raise ValueError(f"metric must be one of {list(metric_labels)}")
    if not 0 <= jitter < box_width / 2:
        raise ValueError("jitter must be non-negative and smaller than box_width / 2.")

    model_names = model_names or {}
    if model_order is None:
        model_order = df["model"].dropna().unique().tolist()
    if len(palette) < len(model_order):
        raise ValueError("Provide at least one palette colour per model.")

    type_order = ["direct", "inner_class", "different_class"]
    type_labels = {
        "direct": "Direct",
        "inner_class": "Inner class",
        "different_class": "Different class",
    }
    hatches = {
        "direct": "///",
        "inner_class": "\\\\\\",
        "different_class": "...",
    }

    rng = np.random.default_rng(seed)
    centers = np.arange(len(model_order))
    offsets = (np.arange(len(type_order)) - 1) * box_width * 1.15

    with plt.rc_context({"font.size": fontsize,
                         "hatch.linewidth": hatch_linewidth}):
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")

        for model_idx, model in enumerate(model_order):
            color = palette[model_idx]

            for type_idx, comparison_type in enumerate(type_order):
                data = df.loc[
                    df["model"].eq(model) & df["type"].eq(comparison_type),
                    metric,
                ].to_numpy(dtype=float)
                data = data[np.isfinite(data)]

                # Keep an empty position if this combination has no valid values.
                if data.size == 0:
                    continue

                position = centers[model_idx] + offsets[type_idx]

                ax.boxplot(
                    [data], positions=[position], widths=box_width,
                    patch_artist=True, showfliers=False, manage_ticks=False,
                    boxprops={
                        "facecolor": "white",
                        "edgecolor": "black",
                        "linewidth": linewidth,
                        "hatch": hatches[comparison_type],
                    },
                    medianprops={"color": "darkred", "linewidth": 1.2},
                    whiskerprops={"color": "black", "linewidth": linewidth},
                    capprops={"color": "black", "linewidth": linewidth},
                )

                x = position + rng.uniform(-jitter, jitter, size=data.size)
                ax.scatter(
                    x, data, s=point_size, color=color,
                    alpha=point_alpha, edgecolors="none", zorder=3,
                )

        ax.set_xticks(centers)
        ax.set_xticklabels([model_names.get(m, m) for m in model_order])
        ax.set_xlim(-0.6, len(model_order) - 0.4)
        ax.set_ylabel(metric_labels[metric])

        ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.35)

        # ax.set_axisbelow(True)
        # ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.35)
        # ax.spines[["top", "right"]].set_visible(False)

        handles = [
            Patch(facecolor="white", edgecolor="black",
                  hatch=hatches[t], linewidth=linewidth,
                  label=type_labels[t])
            for t in type_order
        ]
        ax.legend(
            handles=handles, loc="upper center",
            bbox_to_anchor=(0.5, -0.08), ncol=3,
            frameon=True, handlelength=2.2,
        )

    return fig, ax


#######################################################
################# STATISTICS FUNCTIONS ################
#######################################################

def matched_rank_biserial(diff):
    """Positive -> second condition has larger error than the first."""
    diff = np.asarray(diff, dtype=float)
    diff = diff[np.isfinite(diff) & (diff != 0)]

    if diff.size == 0:
        return np.nan  # No non-zero differences to rank

    ranks = rankdata(np.abs(diff), method="average")
    return np.sum(ranks * np.sign(diff)) / ranks.sum()

def statistical_comparison(df, metric="mae", model_order=None,
                        pairing="pairwise", alpha=0.05,
                        difference_decimals=None):
    """
    Compare direct, inner_class, and different_class within each model.

    pairing:
        "pairwise": each Wilcoxon test uses all available matched pairs.
        "complete": all tests use datasets with all three types available.

    difference_decimals:
        Optional rounding of paired differences before Wilcoxon and
        rank-biserial calculations. None preserves original precision.

    Holm correction is applied to the three pairwise tests within
    each model for the selected metric.
    """
    if pairing not in {"pairwise", "complete"}:
        raise ValueError("pairing must be 'pairwise' or 'complete'.")

    type_order = ["direct", "inner_class", "different_class"]
    type_names = {
        "direct": "Group",
        "inner_class": "Inner class",
        "different_class": "Different class",
    }
    comparisons = [
        ("direct", "inner_class"),
        ("direct", "different_class"),
        ("inner_class", "different_class"),
    ]

    data = df.loc[
        df["type"].isin(type_order),
        ["dataset", "model", "type", metric],
    ].copy()

    if data[["dataset", "model"]].isna().any().any():
        raise ValueError("Dataset and model identifiers must not be missing.")
    if data.duplicated(["dataset", "model", "type"]).any():
        raise ValueError(
            "Expected one row per dataset-model-type. "
            "Filter remaining scenarios or aggregate repeated runs first."
        )

    data[metric] = pd.to_numeric(data[metric], errors="raise")
    data[metric] = data[metric].replace([np.inf, -np.inf], np.nan)

    if model_order is None:
        model_order = data["model"].unique().tolist()

    summary_rows, pairwise_rows = [], []

    for model in model_order:
        model_df = data.loc[data["model"].eq(model)]
        if model_df.empty:
            raise ValueError(f"No results found for model {model!r}.")

        wide = (
            model_df.pivot(index="dataset", columns="type", values=metric)
                    .reindex(columns=type_order)
        )
        complete = wide.dropna()
        descriptive = complete if pairing == "complete" else wide

        summary = {"metric": metric, "model": model}

        for typ in type_order:
            values = descriptive[typ].dropna()
            name = type_names[typ]

            summary[f"{name} N"] = len(values)
            summary[f"{name} median"] = values.median()
            summary[f"{name} Q1"] = values.quantile(0.25)
            summary[f"{name} Q3"] = values.quantile(0.75)

        n, k = complete.shape
        summary["Friedman N"] = n
        summary["Friedman statistic"] = np.nan
        summary["Friedman p"] = np.nan
        summary["Kendall W"] = np.nan

        if n < 3:
            summary["Friedman status"] = "Fewer than 3 complete datasets"
        else:
            matrix = complete.to_numpy()

            # The tie correction degenerates if every dataset has
            # identical values across all three conditions.
            if np.all(matrix == matrix[:, [0]]):
                summary["Friedman status"] = "All within-dataset values tied"
            else:
                statistic, p_value = friedmanchisquare(
                    *(complete[typ].to_numpy() for typ in type_order)
                )
                summary.update({
                    "Friedman statistic": statistic,
                    "Friedman p": p_value,
                    "Kendall W": statistic / (n * (k - 1)),
                    "Friedman status": "OK",
                })

        summary_rows.append(summary)
        model_rows = []

        for first, second in comparisons:
            source = complete if pairing == "complete" else wide
            pairs = source[[first, second]].dropna()

            a = pairs[first].to_numpy()
            b = pairs[second].to_numpy()
            raw_diff = b - a
            diff = raw_diff.copy()

            if difference_decimals is not None:
                diff = np.round(diff, difference_decimals)

            row = {
                "metric": metric,
                "model": model,
                "comparison": f"{type_names[first]} vs {type_names[second]}",
                "N pairs": len(pairs),
                "N nonzero": np.count_nonzero(diff),
                "median difference": np.median(raw_diff) if len(pairs) else np.nan,
                "% first < second": np.mean(diff > 0) * 100 if len(pairs) else np.nan,
                "% tied": np.mean(diff == 0) * 100 if len(pairs) else np.nan,
                "Wilcoxon statistic": np.nan,
                "Wilcoxon p": np.nan,
                "rank-biserial": matched_rank_biserial(diff),
            }

            if len(pairs) == 0:
                row["status"] = "No valid pairs"
            elif np.all(diff == 0):
                # Explicit convention for identical paired observations.
                row.update({
                    "Wilcoxon statistic": 0.0,
                    "Wilcoxon p": 1.0,
                    "status": "All paired differences zero",
                })
            else:
                statistic, p_value = wilcoxon(
                    diff, alternative="two-sided",
                    zero_method="wilcox", method="auto",
                )
                row.update({
                    "Wilcoxon statistic": statistic,
                    "Wilcoxon p": p_value,
                    "status": "OK",
                })

            model_rows.append(row)

        p_values = np.array([r["Wilcoxon p"] for r in model_rows])
        valid = np.isfinite(p_values)
        corrected = np.full(len(model_rows), np.nan)

        if valid.any():
            # Preserve the family of three planned comparisons.
            corrected_all = multipletests(
                np.where(valid, p_values, 1.0), method="holm"
            )[1]
            corrected[valid] = corrected_all[valid]

        for row, adjusted_p in zip(model_rows, corrected):
            row["Holm p"] = adjusted_p
            row["significant"] = (
                bool(adjusted_p < alpha) if np.isfinite(adjusted_p) else pd.NA
            )
            pairwise_rows.append(row)

    return pd.DataFrame(summary_rows), pd.DataFrame(pairwise_rows)



if __name__ == '__main__':

    # 1. Loading the results for all seeds directly from per-seed evaluation outputs
    base_results_path = os.path.join(configs.folders.results, 'evaluation', '02_group_specificity')

    sobol_prot_results, real_prot_results = pd.DataFrame(), pd.DataFrame()
    for seed in SEEDS:
        rep_results_path = os.path.join(base_results_path, f'seed_{seed}')
        real_prot_results_aux = pd.read_csv(os.path.join(rep_results_path, "avg_group_specificity_metrics_('real',).csv"))
        sobol_prot_results_aux = pd.read_csv(os.path.join(rep_results_path, "avg_group_specificity_metrics_('sobol',).csv"))
        real_prot_results_aux['seed'] = seed
        sobol_prot_results_aux['seed'] = seed
        real_prot_results = pd.concat([real_prot_results, real_prot_results_aux], axis = 0, ignore_index = True)
        sobol_prot_results = pd.concat([sobol_prot_results, sobol_prot_results_aux], axis = 0, ignore_index = True)
    real_prot_results = real_prot_results.drop(columns = ['data_type'])
    sobol_prot_results = sobol_prot_results.drop(columns = ['data_type'])
    # Drop spark tests to only account for the 46 UCR datasets
    real_prot_results = real_prot_results[real_prot_results['dataset'] != 'sparktests']
    sobol_prot_results = sobol_prot_results[sobol_prot_results['dataset'] != 'sparktests']
    # Averaging the results across seeds
    overall_real_prot_results = real_prot_results.drop(columns=['seed']).groupby(['dataset', 'model', 'type', 'representation_type']).mean().reset_index()
    overall_real_prot_results_std = real_prot_results.drop(columns=['seed']).groupby(['dataset', 'model', 'type', 'representation_type']).std().reset_index()
    overall_sobol_prot_results = sobol_prot_results.drop(columns=['seed']).groupby(['dataset', 'model', 'type', 'representation_type']).mean().reset_index()
    overall_sobol_prot_results_std = sobol_prot_results.drop(columns=['seed']).groupby(['dataset', 'model', 'type', 'representation_type']).std().reset_index()
    # Storing these results
    overall_real_prot_results.to_csv(os.path.join(base_results_path, 'averaged_real_prot_metrics_across_seeds.csv'), index = False)
    overall_sobol_prot_results.to_csv(os.path.join(base_results_path, 'averaged_sobol_prot_metrics_across_seeds.csv'), index = False)
    overall_real_prot_results_std.to_csv(os.path.join(base_results_path, 'averaged_real_prot_metrics_std_across_seeds.csv'), index = False)
    overall_sobol_prot_results_std.to_csv(os.path.join(base_results_path, 'averaged_sobol_prot_metrics_std_across_seeds.csv'), index = False)

    target_rep_dict = dict(
        global_median = 'Global',
        per_class_median = 'Per-class',
        medoid = 'Medoid',
        mean = 'Mean',
        median = 'Median',
        random = 'Random',
        mode = 'Mode',
        spline = 'Spline'
    )
    metric_dict = dict(
        mse = 'MSE',
        mae = 'MAE',
        rmse = 'RMSE',
        smape = 'SMAPE'
    )

    for df, df_name in zip([overall_real_prot_results, overall_sobol_prot_results], ['real', 'sobol']):

        for target_rep in target_rep_dict.keys():   

            results = df[df['representation_type'] == target_rep]

            # Checking the valid results
            def check_valid_results(df, metric="mae"):
                valid = np.isfinite(df[metric].to_numpy(dtype=float))
                counts = (
                    df.assign(valid=valid)
                    .groupby(["model", "type"], sort=False)
                    .agg(total=("valid", "size"), valid=("valid", "sum"))
                )
                counts["invalid"] = counts["total"] - counts["valid"]
                model_counts = counts.groupby("model", sort=False).sum()
                return counts, model_counts

            metric = 'mae'  # any metric serves, as the whole row will be nan values!
            counts_by_type, counts_by_model = check_valid_results(results, metric)

            print(f"\n[{df_name} | {target_rep}] Results per model and comparison type:")
            print(counts_by_type.to_markdown())
            print(f"\n[{df_name} | {target_rep}] Total results per model:")
            print(counts_by_model.to_markdown())

            # Grouped boxplots
            for metric in metric_dict.keys():

                fig, ax = plot_grouped_error_boxplots(
                    results,
                    palette = plots.palettes.custom_palette,  # Colours follow model_order
                    metric = metric,
                    model_names = model_names,
                    model_order = model_order,
                    box_width = 0.20,
                    point_alpha = 0.45,
                    hatch_linewidth = 0.2,
                    linewidth = 0.8
                )

                fig.savefig(os.path.join(target_fig_path, f'group_specificity_{target_rep}_{metric}_{df_name}.pdf'), dpi = 300, bbox_inches='tight')
                plt.close(fig)


                # Statistical comparisons (complete pairing keeps Friedman, Wilcoxon post-hoc, and medians aligned on the same datasets)

                summary_df, pairwise_df = statistical_comparison(
                    results,
                    metric = metric,
                    model_order = model_order,
                    pairing = "complete",
                )

                # Apply your paper naming convention.
                summary_df["model"] = summary_df["model"].replace(model_names)
                pairwise_df["model"] = pairwise_df["model"].replace(model_names)
                pairwise_table = pairwise_df.pivot(
                    index="model",
                    columns="comparison",
                    values=[
                        "N pairs", "median difference", "Wilcoxon p",
                        "Holm p", "rank-biserial",
                    ],
                )
                # Put comparisons at the top column level.
                pairwise_table = pairwise_table.swaplevel(0, 1, axis=1)
                comparison_order = pairwise_df["comparison"].unique()
                pairwise_table = pairwise_table.reindex(
                    columns=comparison_order, level=0
                )
                pairwise_table = pairwise_table.reindex(summary_df["model"])

                summary_df.to_csv(os.path.join(target_results_path, f'statistical_summary_{target_rep}_{metric}_{df_name}.csv'), index = False)
                pairwise_table.to_csv(os.path.join(target_results_path, f'statistical_pairwise_{target_rep}_{metric}_{df_name}.csv'), index = True)


