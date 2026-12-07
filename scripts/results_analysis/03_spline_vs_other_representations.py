from decode_ts.plotting import Plots
from decode_ts.utils import load_configs
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd
import numpy as np
plots = Plots()
from matplotlib.patches import Patch
from matplotlib.colors import to_rgba
from scipy.stats import friedmanchisquare

#######################################################
################# BASE CONFIGURATIONS #################
#######################################################

# Configs
configs = load_configs()
# testing seeds
SEEDS = [5, 23, 47, 71, 97]
model_names = dict(
    rocket = 'MiniROCKET',
    stsf = 'STSF',
    logreg = 'LogReg',
    gaussian = 'GaussianNB',
    dt = 'DT',
    svm = 'SVM'
)
representation_names = dict(
    global_median = 'Global',
    per_class_median = 'Per-class',
    random = 'Random',
    mean = 'Mean',
    medoid = 'Medoid',
    median = 'Median',
    mode = 'Mode',
    spline = 'Spline'
)
model_order = ['rocket', 'stsf', 'logreg', 'gaussian', 'dt', 'svm']
representation_order = ['global_median', 'per_class_median', 'random', 'mean', 'medoid', 'median', 'mode', 'spline']
# figure path for the results
target_fig_path = os.path.join(configs.folders.figures, '03_spline_vs_other_representations')
target_results_path = os.path.join(configs.folders.results, "post_processing", "03_spline_vs_other_representations")
os.makedirs(target_fig_path, exist_ok = True)
os.makedirs(target_results_path, exist_ok = True)


#######################################################
#################### PLOT FUNCTIONS ###################
#######################################################

def plot_boxplots(
        df, palette, model_names, model_order,
        representation_names, representation_order,
        target_col="mae", figsize=(12, 5),
        fill_alpha=0.3, linewidth=1.2, hatch_linewidth=0.8,
        fontsize=12, point_size=18, point_alpha=0.65,
        seed=42):

    if len(model_order) != len(set(model_order)):
        raise ValueError("model_order contains duplicate names.")
    if len(representation_order) != len(set(representation_order)):
        raise ValueError("representation_order contains duplicate names.")
    if len(palette) < len(model_order):
        raise ValueError("Provide at least one colour per model.")

    data = df.loc[
        df["model"].isin(model_order)
        & df["representation_type"].isin(representation_order)
    ].copy()

    if data.duplicated(["dataset", "model", "representation_type"]).any():
        raise ValueError(
            "Expected one row per dataset–model–representation. "
            "Filter data_type or other repeated scenarios first."
        )

    hatches = ["", "///", "\\\\", "|||", "xxx", "...", "+++", "ooo"]
    if len(representation_order) > len(hatches):
        raise ValueError("Provide additional hatch patterns.")

    centers = np.arange(len(model_order))
    n_representations = len(representation_order)
    spacing = 0.8 / n_representations
    box_width = min(spacing * 0.85, 0.3)
    offsets = (
        np.arange(n_representations) - (n_representations - 1) / 2
    ) * spacing
    jitter = box_width * 0.3

    rng = np.random.default_rng(seed)

    with plt.rc_context({"font.size": fontsize,
                         "hatch.linewidth": hatch_linewidth}):
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")

        for model_idx, model in enumerate(model_order):
            color = palette[model_idx]

            for rep_idx, representation in enumerate(representation_order):
                values = data.loc[
                    data["model"].eq(model)
                    & data["representation_type"].eq(representation),
                    target_col,
                ].to_numpy(dtype=float)

                values = values[np.isfinite(values)]
                if values.size == 0:
                    continue

                position = centers[model_idx] + offsets[rep_idx]

                ax.boxplot(
                    [values], positions=[position], widths=box_width,
                    patch_artist=True, showfliers=False, manage_ticks=False,
                    boxprops={
                        "facecolor": "white",
                        "edgecolor": "black",
                        "linewidth": linewidth,
                        "hatch": hatches[rep_idx],
                    },
                    medianprops={"color": "darkred", "linewidth": 1.6},
                    whiskerprops={"color": "black", "linewidth": linewidth},
                    capprops={"color": "black", "linewidth": linewidth},
                )

                x = position + rng.uniform(-jitter, jitter, size=values.size)
                ax.scatter(
                    x, values, s=point_size, color=color,
                    alpha=point_alpha, edgecolors="none", zorder=3,
                )

        ax.set_xticks(centers)
        ax.set_xticklabels([model_names.get(m, m) for m in model_order])
        ax.set_ylabel(target_col.upper())
        # ax.set_ylim(-0.03, 1.05)
        ax.set_xlim(-0.6, len(model_order) - 0.4)

        ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.35)

        handles = [
            Patch(
                facecolor="white", edgecolor="black",
                hatch=hatches[i], linewidth=linewidth,
                label=representation_names.get(rep, rep),
            )
            for i, rep in enumerate(representation_order)
        ]
        ax.legend(
            handles=handles, loc="upper center",
            bbox_to_anchor=(0.5, -0.12),
            ncol=n_representations, frameon=True, handlelength=2.2,
        )

    return fig, ax


#######################################################
################# STATISTICS FUNCTIONS ################
#######################################################

def representation_friedman_table(
        df, metric="mae", model_order=None, model_names=None,
        representation_order=None, representation_names=None,
        agg="mean"):

    if agg not in {"mean", "median"}:
        raise ValueError("agg must be 'mean' or 'median'.")

    model_names = model_names or {}
    representation_names = representation_names or {}

    # Compare only reconstruction errors within the original group.
    data = df.copy()

    if model_order is None:
        model_order = data["model"].dropna().unique().tolist()
    if representation_order is None:
        representation_order = (
            data["representation_type"].dropna().unique().tolist()
        )

    if len(representation_order) < 3:
        raise ValueError("Friedman requires at least three representations.")
    if len(representation_order) != len(set(representation_order)):
        raise ValueError("representation_order contains duplicate names.")

    data = data.loc[
        data["model"].isin(model_order)
        & data["representation_type"].isin(representation_order)
    ]

    if data.duplicated(["dataset", "model", "representation_type"]).any():
        raise ValueError(
            "Expected one row per dataset–model–representation. "
            "Filter repeated data_type values or other scenarios first."
        )

    rows = []
    matched_data = {}

    for model in model_order:
        wide = (
            data.loc[data["model"].eq(model)]
                .pivot(index="dataset", columns="representation_type",
                       values=metric)
                .reindex(columns=representation_order)
                .replace([np.inf, -np.inf], np.nan)
        )

        complete = wide.dropna()
        matched_data[model] = complete

        n = len(complete)
        k = len(representation_order)

        row = {"Model": model_names.get(model, model)}

        for representation in representation_order:
            label = representation_names.get(representation, representation)
            row[label] = (
                complete[representation].mean()
                if agg == "mean"
                else complete[representation].median()
            )

        row.update({
            "N": n,
            "Friedman statistic": np.nan,
            "Friedman p": np.nan,
            "Kendall W": np.nan,
            "Status": "Fewer than 3 complete datasets",
        })

        if n >= 3:
            values = complete.to_numpy(dtype=float)

            if np.all(values == values[:, [0]]):
                row["Status"] = "All within-dataset values tied"
            else:
                statistic, p_value = friedmanchisquare(
                    *(complete[r].to_numpy() for r in representation_order)
                )

                row.update({
                    "Friedman statistic": statistic,
                    "Friedman p": p_value,
                    "Kendall W": statistic / (n * (k - 1)),
                    "Status": "OK",
                })

        rows.append(row)

    return pd.DataFrame(rows), matched_data


if __name__ == '__main__':

    # 1. Loading the results for all seeds directly from per-seed evaluation outputs (both real and sobol)
    base_results_path = os.path.join(configs.folders.results, 'evaluation', '02_group_specificity')

    real_prot_results, sobol_prot_results = pd.DataFrame(), pd.DataFrame()
    for seed in SEEDS:
        rep_results_path = os.path.join(base_results_path, f"seed_{seed}")
        real_prot_results_aux = pd.read_csv(os.path.join(rep_results_path, "avg_group_specificity_metrics_('real',).csv"))
        sobol_prot_results_aux = pd.read_csv(os.path.join(rep_results_path, "avg_group_specificity_metrics_('sobol',).csv"))
        real_prot_results_aux['seed'] = seed
        sobol_prot_results_aux['seed'] = seed
        real_prot_results = pd.concat([real_prot_results, real_prot_results_aux], axis = 0, ignore_index = True)
        sobol_prot_results = pd.concat([sobol_prot_results, sobol_prot_results_aux], axis = 0, ignore_index = True)

    real_prot_results = real_prot_results.drop(columns = ['data_type'])
    sobol_prot_results = sobol_prot_results.drop(columns = ['data_type'])
    real_prot_results = real_prot_results[real_prot_results['dataset'] != 'sparktests']
    sobol_prot_results = sobol_prot_results[sobol_prot_results['dataset'] != 'sparktests']

    # Averaging the results across seeds
    overall_real_prot_results = real_prot_results.drop(columns=['seed']).groupby(['dataset', 'model', 'type', 'representation_type']).mean().reset_index()
    overall_real_prot_results_std = real_prot_results.drop(columns=['seed']).groupby(['dataset', 'model', 'type', 'representation_type']).std().reset_index()
    overall_sobol_prot_results = sobol_prot_results.drop(columns=['seed']).groupby(['dataset', 'model', 'type', 'representation_type']).mean().reset_index()
    overall_sobol_prot_results_std = sobol_prot_results.drop(columns=['seed']).groupby(['dataset', 'model', 'type', 'representation_type']).std().reset_index()

    # Storing the averaged results consistently with scripts 01 and 02
    overall_real_prot_results.to_csv(os.path.join(base_results_path, 'averaged_real_prot_metrics_across_seeds.csv'), index = False)
    overall_sobol_prot_results.to_csv(os.path.join(base_results_path, 'averaged_sobol_prot_metrics_across_seeds.csv'), index = False)
    overall_real_prot_results_std.to_csv(os.path.join(base_results_path, 'averaged_real_prot_metrics_std_across_seeds.csv'), index = False)
    overall_sobol_prot_results_std.to_csv(os.path.join(base_results_path, 'averaged_sobol_prot_metrics_std_across_seeds.csv'), index = False)

    metric_dict = dict(
        mae = 'MAE',
        mse = 'MSE',
        rmse = 'RMSE',
        smape = 'SMAPE'
    )

    for df, df_name in zip([overall_real_prot_results, overall_sobol_prot_results], ['real', 'sobol']):

        # Focusing only on the direct approach
        target_results = df[df['type'] == 'direct'].drop(columns = ['type'])

        # Plotting the boxplots for the different representation types, per model, for all the metrics
        for metric in metric_dict.keys():
            fig, ax = plot_boxplots(
                target_results,
                palette=plots.palettes.custom_palette,
                model_names=model_names,
                model_order=model_order,
                representation_names=representation_names,
                representation_order=representation_order,
                target_col=metric,
                hatch_linewidth=0.2,
                linewidth=0.8,
                point_alpha=0.35
            )
            ax.set_ylabel(metric_dict[metric] if metric in metric_dict.keys() else metric)
            fig.savefig(os.path.join(target_fig_path, f"spline_vs_other_representations_{metric}_{df_name}.pdf"), bbox_inches = 'tight', dpi = 300)
            plt.close(fig)

            # Statistical test (mean summary matching Table 10, plus median summary for non-parametric reporting)
            friedman_table, matched_data = representation_friedman_table(
                target_results,
                metric=metric,
                model_order=model_order,
                model_names=model_names,
                representation_order=representation_order,
                representation_names=representation_names,
                agg="mean",
            )
            friedman_table.to_csv(os.path.join(target_results_path, f'statistical_summary_spline_vs_other_representations_{metric}_{df_name}.csv'), index = False)

            friedman_median_table, _ = representation_friedman_table(
                target_results,
                metric=metric,
                model_order=model_order,
                model_names=model_names,
                representation_order=representation_order,
                representation_names=representation_names,
                agg="median",
            )
            friedman_median_table.to_csv(os.path.join(target_results_path, f'statistical_summary_median_spline_vs_other_representations_{metric}_{df_name}.csv'), index = False)



