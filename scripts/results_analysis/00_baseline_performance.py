from decode_ts.plotting import Plots
from decode_ts.utils import load_configs
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd
import numpy as np
plots = Plots()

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
target_fig_path = os.path.join(configs.folders.figures, '00_baseline_performance')
target_results_path = os.path.join(configs.folders.results, "post_processing", "00_baseline_performance")
os.makedirs(target_fig_path, exist_ok = True)
os.makedirs(target_results_path, exist_ok = True)

#######################################################
#################### PLOT FUNCTIONS ###################
#######################################################

def plot_baseline_boxplots(df, metric="mcc", model_names=None,
                           model_order=None, box_colors=None,
                           scatter_colors=None, figsize=(9, 5),
                           fontsize=12, jitter=0.12, point_size=24,
                           point_alpha=0.65, seed=42, ax=None):
    metric_labels = {
        "mcc": "MCC",
        "f1": "F1-score",
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
    }
    # if metric not in metric_labels:
    #     raise ValueError(f"metric must be one of {list(metric_labels)}")

    model_names = model_names or {}
    box_colors = box_colors or {}
    scatter_colors = scatter_colors or {}
    if model_order is None:
        model_order = df["model"].dropna().unique().tolist()

    values = [
        df.loc[df["model"].eq(model), metric].dropna().to_numpy()
        for model in model_order
    ]
    if any(len(v) == 0 for v in values):
        raise ValueError("At least one selected model has no valid metric values.")

    positions = np.arange(1, len(model_order) + 1)
    rng = np.random.default_rng(seed)

    with plt.rc_context({"font.size": fontsize}):
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize, layout="constrained")
        else:
            fig = ax.get_figure()

        boxes = ax.boxplot(
            values, positions=positions, widths=0.35,
            patch_artist=True, showfliers=False,
            boxprops={"edgecolor": "black", "linewidth": 1.2},
            medianprops={"color": "darkred", "linewidth": 2.0},
            whiskerprops={"color": "black", "linewidth": 1.2},
            capprops={"color": "black", "linewidth": 1.2},
        )

        for i, (position, model, data, box) in enumerate(zip(
                positions, model_order, values, boxes["boxes"])):
            box.set_facecolor(box_colors.get(model, "#FFFFFF"))

            x = position + rng.uniform(-jitter, jitter, size=len(data))
            ax.scatter(
                x, data, s=point_size,
                color=scatter_colors[i % len(scatter_colors)],
                alpha=point_alpha, edgecolors="none", zorder=3,
            )

        ax.set_xticks(positions)
        ax.set_xticklabels([model_names.get(m, m) for m in model_order])
        ax.set_ylabel(metric_labels[metric] if metric in metric_labels.keys() else metric)

        ax.set_axisbelow(True)
        ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.35)
        # ax.spines[["top", "right"]].set_visible(False)

    return fig, ax


if __name__ == '__main__':

    # 1. Loading the results for all seeds + concatenating them
    # (fall back to pre-aggregated CSVs if raw per-seed directories are absent)

    base_results_path = os.path.join(configs.folders.results, 'baseline_metrics')
    per_seed_csv = os.path.join(target_results_path, 'per_seed_metrics.csv')
    avg_csv = os.path.join(target_results_path, 'averaged_mcc_across_seeds.csv')

    if os.path.exists(os.path.join(base_results_path, f'seed_{SEEDS[0]}', 'metrics.csv')):
        overall_df = pd.DataFrame()
        for seed in SEEDS:
            results_path = os.path.join(base_results_path, f'seed_{seed}')
            df = pd.read_csv(os.path.join(results_path, 'metrics.csv'))
            df['seed'] = seed
            df = df[df['dataset'] != 'sparktests']
            overall_df = pd.concat([overall_df, df], axis=0, ignore_index=True)
        overall_df.to_csv(per_seed_csv, index=False)

        # 2. Mean + Std per dataset-model combination
        new_df = overall_df[['dataset', 'model', 'mcc', 'seed']].groupby(['dataset', 'model']).agg({'mcc': ['mean', 'std']}).reset_index()
        new_df.columns = ['dataset', 'model', 'mcc_mean', 'mcc_std']
        new_df.to_csv(avg_csv, index=False)
    elif os.path.exists(avg_csv):
        new_df = pd.read_csv(avg_csv)
    else:
        overall_df = pd.read_csv(per_seed_csv)
        new_df = overall_df[['dataset', 'model', 'mcc', 'seed']].groupby(['dataset', 'model']).agg({'mcc': ['mean', 'std']}).reset_index()
        new_df.columns = ['dataset', 'model', 'mcc_mean', 'mcc_std']
        new_df.to_csv(avg_csv, index=False)

    # combined 2-panel boxplot (mean + std across datasets) with top panel titles
    with plt.rc_context({
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
    }):
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.5), layout="constrained")
        panel_specs = [
            ("mcc_mean", "MCC Mean (across seeds)", r"\textbf{(a)} Mean MCC across seeds"),
            ("mcc_std", "MCC Std (across seeds)", r"\textbf{(b)} MCC standard deviation across seeds"),
        ]
        for ax, (metric, ylabel, title) in zip(axes, panel_specs):
            plot_baseline_boxplots(
                new_df,
                metric=metric,
                model_names=model_names,
                model_order=model_order,
                scatter_colors=plots.palettes.custom_palette,
                point_alpha=0.45,
                fontsize=12,
                ax=ax,
            )
            ax.set_ylabel(ylabel)
            ax.set_title(title, pad=9)
            ax.set_ylim(-0.22, 1.06)
            ax.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

        fig.savefig(
            os.path.join(target_fig_path, "baseline_mcc_mean_and_std_boxplot.pdf"),
            dpi=300, bbox_inches="tight",
        )
        fig.savefig(
            os.path.join(target_fig_path, "baseline_mcc_mean_and_std_boxplot.png"),
            dpi=300, bbox_inches="tight",
        )
        plt.close(fig)

    # boxplot for the mean and std across datasets
    for metric in ['mcc_mean', 'mcc_std']:
        fig, ax = plot_baseline_boxplots(
            new_df,
            metric = metric,
            figsize = (8, 4),
            model_names = model_names,
            model_order = model_order,
            scatter_colors = plots.palettes.custom_palette,
            point_alpha = 0.45
        )
        if metric == 'mcc_mean':
            ax.set_ylabel('MCC Mean (across seeds)')
        else:
            ax.set_ylabel('MCC Std (across seeds)')
        fig.savefig(os.path.join(target_fig_path, f'baseline_{metric}_boxplot.pdf'), dpi = 300, bbox_inches = 'tight')
        plt.close(fig)


    # 3. Counting the number of wins per model (across datasets) based on the mean MCC metric

    def count_model_wins(df, metric="mcc", model_names=None,
                        model_order=None, atol=1e-12):
        if df.duplicated(["dataset", "model"]).any():
            raise ValueError("Expected one row per dataset–model pair.")

        model_names = model_names or {}
        if model_order is None:
            model_order = df["model"].dropna().unique().tolist()

        scores = df.pivot(index="dataset", columns="model", values=metric)
        scores = scores.reindex(columns=model_order)

        # Compare models only on datasets with valid scores for every selected model.
        scores = scores.dropna()

        if scores.empty:
            raise ValueError("No datasets have valid scores for every selected model.")

        best = scores.max(axis=1)
        winners = pd.DataFrame(
            np.isclose(scores.to_numpy(), best.to_numpy()[:, None],
                    rtol=0, atol=atol),
            index=scores.index, columns=scores.columns,
        )
        n_winners = winners.sum(axis=1)

        summary = pd.DataFrame({
            "outright_wins": winners.loc[n_winners.eq(1)].sum(),
            "tied_wins": winners.loc[n_winners.gt(1)].sum(),
            "total_wins": winners.sum(),
            "fractional_wins": winners.div(n_winners, axis=0).sum(),
        })
        summary["win_rate_pct"] = 100 * summary["total_wins"] / len(scores)
        summary.index.name = "model"
        summary = summary.sort_values(
            ["fractional_wins", "outright_wins"], ascending=False
        )

        per_dataset = pd.DataFrame({
            "best_score": best,
            "winning_models": winners.apply(
                lambda row: ", ".join(
                    model_names.get(m, m) for m in row.index[row]
                ), axis=1
            ),
            "n_winners": n_winners,
        })

        summary = summary.rename(index=model_names)
        return summary, per_dataset
    
    metric = "mcc_mean"
    win_summary, dataset_winners = count_model_wins(
        new_df, metric=metric, model_names=model_names,
        model_order=model_order,
    )

    win_summary.to_csv(os.path.join(target_results_path, f'baseline_{metric}_win_summary.csv'), index = True)
    dataset_winners.to_csv(os.path.join(target_results_path, f'baseline_{metric}_dataset_winners.csv'), index = True)


