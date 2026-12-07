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
target_fig_path = os.path.join(configs.folders.figures, '04_prediction_preservation')
target_results_path = os.path.join(configs.folders.results, "post_processing", "04_prediction_preservation")
os.makedirs(target_fig_path, exist_ok = True)
os.makedirs(target_results_path, exist_ok = True)


#######################################################
#################### PLOT FUNCTIONS ###################
#######################################################

def plot_pooled_accuracy(df, palette, model_names, model_order,
                         representation_names, representation_order,
                         accuracy_col="pooled_accuracy", figsize=(12, 5),
                         fill_alpha=0.3, linewidth=1.2,
                         hatch_linewidth=0.8, fontsize=12):
    data = df.loc[
        df["model"].isin(model_order)
        & df["representation_type"].isin(representation_order)
    ]

    if data.duplicated(["model", "representation_type"]).any():
        raise ValueError("Expected one row per model–representation pair.")
    if palette is not None and len(palette) < len(representation_order):
        raise ValueError("Provide at least one colour per representation.")

    accuracy = (
        data.pivot(index="model", columns="representation_type",
                   values=accuracy_col)
            .reindex(index=model_order, columns=representation_order)
    )

    hatches = ["", "///", "\\\\", "|||", "xxx", "...", "+++", "ooo"]
    if len(representation_order) > len(hatches):
        raise ValueError("Provide additional hatch patterns.")

    centers = np.arange(len(model_order))
    n_representations = len(representation_order)
    bar_width = 0.8 / n_representations
    offsets = (
        np.arange(n_representations) - (n_representations - 1) / 2
    ) * bar_width

    with plt.rc_context({"font.size": fontsize,
                         "hatch.linewidth": hatch_linewidth}):
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")

        for model_idx, model in enumerate(model_order):
            for rep_idx, representation in enumerate(representation_order):
                value = accuracy.loc[model, representation]
                if not np.isfinite(value):
                    continue

                ax.bar(
                    centers[model_idx] + offsets[rep_idx], value,
                    width=bar_width * 0.92,
                    facecolor=to_rgba(palette[rep_idx], fill_alpha) if palette is not None else "white",
                    edgecolor="black", linewidth=linewidth,
                    hatch=hatches[rep_idx], zorder=3,
                )

        ax.set_xticks(centers)
        ax.set_xticklabels([model_names.get(m, m) for m in model_order])
        ax.set_ylabel("Pooled accuracy")
        ax.set_ylim(0, 1.05)
        ax.set_xlim(-0.6, len(model_order) - 0.4)

        handles = [
            Patch(
                facecolor=to_rgba(palette[i], fill_alpha) if palette is not None else "white",
                edgecolor="black",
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

def plot_grouped_accuracy_boxplots(
        df, palette, model_names, model_order,
        representation_names, representation_order,
        accuracy_col="accuracy", figsize=(12, 5),
        fill_alpha=0.3, linewidth=1.2, hatch_linewidth=0.8,
        fontsize=12, point_size=18, point_alpha=0.65,
        seed=42, hatches = None):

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

    hatches = ["", "///", "\\\\", "|||", "xxx", "...", "+++", "ooo"] if hatches is None else hatches
    # if len(representation_order) > len(hatches):
    #     raise ValueError("Provide additional hatch patterns.")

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
                    accuracy_col,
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
        ax.set_ylabel("Accuracy")
        ax.set_ylim(-0.03, 1.05)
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
    
if __name__ == '__main__':
    
    # 1. Loading the results for all seeds + concatenating them (for both real and sobol)
    base_results_path = os.path.join(configs.folders.results, "evaluation", "03_prediction_preservation")

    def check_valid_results(df, metric="accuracy"):
        valid = np.isfinite(df[metric].to_numpy(dtype=float))

        counts = (
            df.assign(valid=valid)
            .groupby(["model", "representation_type"], sort=False)
            .agg(total=("valid", "size"), valid=("valid", "sum"))
        )
        counts["invalid"] = counts["total"] - counts["valid"]

        model_counts = counts.groupby("model", sort=False).sum()

        return counts, model_counts

    for data_type in ['real', 'sobol']:
        results = pd.DataFrame()
        for seed in SEEDS:
            results_path = os.path.join(base_results_path, f"seed_{seed}")
            # loading the dataframes
            results_aux = pd.read_csv(os.path.join(results_path, f"prediction_preservation_('{data_type}',).csv"))
            results_aux['seed'] = seed
            # concatenating the results
            results = pd.concat([results, results_aux], axis = 0, ignore_index = True)
        # Removing the spark tests dataset from the results
        results = results[results['dataset'] != 'sparktests']
        if 'data_type' in results.columns:
            results = results.drop(columns = ['data_type'])

        # Compute, per seed, the true pooled results (summed correct / summed total) and macro-averaged dataset accuracy
        pooled_results = results.groupby(['seed', 'model', 'representation_type']).agg(
            macro_accuracy = ('accuracy', 'mean'),
            pooled_n_total_preds = ('n_total_preds', 'sum'),
            pooled_n_correct_preds = ('n_correct_preds', 'sum'),
        ).reset_index()
        pooled_results['pooled_accuracy'] = (
            pooled_results['pooled_n_correct_preds'] / pooled_results['pooled_n_total_preds']
        )

        # Averaging per-dataset results across seeds
        overall_results = results.groupby(['dataset', 'model', 'representation_type']).agg(
            accuracy = ('accuracy', 'mean'),
            accuracy_std = ('accuracy', 'std'),
            n_seeds = ('seed', 'nunique'),
        ).reset_index()

        # Averaging per-seed pooled results across seeds
        overall_pooled_results = pooled_results.groupby(['model', 'representation_type']).agg(
            pooled_accuracy = ('pooled_accuracy', 'mean'),
            pooled_accuracy_std = ('pooled_accuracy', 'std'),
            macro_accuracy = ('macro_accuracy', 'mean'),
            macro_accuracy_std = ('macro_accuracy', 'std'),
        ).reset_index()

        # Summed pooled accuracy across all five seeds (matches Table 11 in paper)
        added_pooled_results = pooled_results.groupby(['model', 'representation_type']).agg(
            pooled_n_correct_preds = ('pooled_n_correct_preds', 'sum'),
            pooled_n_total_preds = ('pooled_n_total_preds', 'sum'),
        ).reset_index()
        added_pooled_results['pooled_accuracy'] = (
            added_pooled_results['pooled_n_correct_preds'] / added_pooled_results['pooled_n_total_preds']
        )

        # Storing the per-data-type aggregated dataframes
        overall_results.to_csv(os.path.join(target_results_path, f'averaged_prediction_preservation_metrics_across_seeds_{data_type}.csv'), index = False)
        overall_pooled_results.to_csv(os.path.join(target_results_path, f'averaged_prediction_preservation_pooled_metrics_across_seeds_{data_type}.csv'), index = False)
        added_pooled_results.to_csv(os.path.join(target_results_path, f'added_prediction_preservation_pooled_metrics_across_seeds_{data_type}.csv'), index = False)

        counts_by_type, counts_by_model = check_valid_results(overall_results, metric = 'accuracy')
        print(f"\n[{data_type}] Results per model and representation type:")
        print(counts_by_type.to_markdown())

        # Compute summary comparison table (matches Table 11: correct preds, total preds, mean/median per-dataset accuracy, pooled accuracy)
        mean_median = overall_results.groupby(["model", "representation_type"]).agg(
            n_datasets = ("dataset", "nunique"),
            mean_accuracy = ("accuracy", "mean"),
            median_accuracy = ("accuracy", "median"),
        ).reset_index()

        summary_table = (
            added_pooled_results.rename(columns = {
                'pooled_n_correct_preds': 'n_correct_preds',
                'pooled_n_total_preds': 'n_total_preds',
            })
            .merge(mean_median, on = ['model', 'representation_type'], how = 'left')
            .merge(
                overall_pooled_results[['model', 'representation_type', 'pooled_accuracy', 'pooled_accuracy_std']].rename(
                    columns = {
                        'pooled_accuracy': 'seed_pooled_accuracy_mean',
                        'pooled_accuracy_std': 'seed_pooled_accuracy_std',
                    }
                ),
                on = ['model', 'representation_type'],
                how = 'left',
            )
        )
        model_rank = {m: i for i, m in enumerate(model_order)}
        rep_rank = {r: i for i, r in enumerate(representation_order)}
        summary_table = summary_table.sort_values(
            by = ['representation_type', 'model'],
            key = lambda col: col.map(rep_rank) if col.name == 'representation_type' else col.map(model_rank),
        ).reset_index(drop = True)
        summary_table.to_csv(os.path.join(target_results_path, f'prediction_preservation_summary_{data_type}.csv'), index = False)

        for target_rep in representation_order:
            rep_sub = summary_table[summary_table["representation_type"] == target_rep]
            print(f"\n[{data_type}] Prediction preservation summary for representation type: {target_rep}")
            print(rep_sub[['model', 'n_datasets', 'n_correct_preds', 'n_total_preds', 'mean_accuracy', 'median_accuracy', 'pooled_accuracy']].to_markdown(index = False))

        # Grouped boxplot across all representations
        fig, ax = plot_grouped_accuracy_boxplots(
            overall_results,
            palette=plots.palettes.custom_palette,
            model_names=model_names,
            model_order=model_order,
            representation_names=representation_names,
            representation_order=representation_order,
            accuracy_col="accuracy",
            hatch_linewidth=0.5,
            linewidth=1.0,
        )
        ax.set_ylabel('Fidelity')
        fig.savefig(os.path.join(target_fig_path, f"grouped_accuracy_boxplots_spline_vs_other_representations_{data_type}.pdf"), dpi=300, bbox_inches='tight')
        plt.close(fig)

        # Grouped boxplot with only median and spline representations
        fig, ax = plot_grouped_accuracy_boxplots(
            overall_results,
            palette=plots.palettes.custom_palette,
            model_names=model_names,
            model_order=model_order,
            representation_names=representation_names,
            representation_order=['median', 'spline'],
            accuracy_col="accuracy",
            figsize = (8, 4),
            hatch_linewidth=0.5,
            linewidth=1.0,
        )
        ax.set_ylabel('Fidelity')
        fig.savefig(os.path.join(target_fig_path, f"grouped_accuracy_boxplots_spline_vs_median_{data_type}.pdf"), dpi=300, bbox_inches='tight')
        plt.close(fig)

        # Grouped boxplot with only median and spline representations
        fig, ax = plot_grouped_accuracy_boxplots(
            overall_results,
            palette=plots.palettes.custom_palette,
            model_names=model_names,
            model_order=model_order,
            representation_names=representation_names,
            representation_order=['global_median', 'per_class_median', 'mean', 'median', 'mode', 'spline'],
            accuracy_col="accuracy",
            figsize = (8, 4),
            hatch_linewidth=0.5,
            linewidth=1.0,
        )
        ax.set_ylabel('Fidelity')
        fig.savefig(os.path.join(target_fig_path, f"grouped_accuracy_boxplots_multiple_{data_type}.pdf"), dpi=300, bbox_inches='tight')


