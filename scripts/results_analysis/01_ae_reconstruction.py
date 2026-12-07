from decode_ts.plotting import Plots
from decode_ts.utils import load_configs
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd
import numpy as np
plots = Plots()
from scipy.stats import pearsonr, spearmanr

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
target_fig_path = os.path.join(configs.folders.figures, '01_ae_reconstruction')
target_results_path = os.path.join(configs.folders.results, "post_processing", "01_ae_reconstruction")
os.makedirs(target_fig_path, exist_ok = True)
os.makedirs(target_results_path, exist_ok = True)

#######################################################
#################### PLOT FUNCTIONS ###################
#######################################################

def plot_fidelity_boxplots(df, metric="fidelity", model_names=None,
                           model_order=None, box_colors=None,
                           scatter_colors=None, figsize=(9, 5),
                           fontsize=12, jitter=0.12, point_size=24,
                           point_alpha=0.65, seed=42):
    metric_labels = {
        "fidelity": "Fidelity",
        "correctness": "Correctness",
        "fidelity_std": "Fidelity Std",
        "correctness_std": "Correctness Std",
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
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")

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

def plot_ae_vs_prototype(ae_metrics, target_prot_results, model,
                        ae_metric="mae", prototype_metric="mae",
                        color="#365F82", figsize=(9, 6),
                        point_size=40, label_fontsize=8):
    ae_data = ae_metrics[["dataset", ae_metric]].rename(
        columns={ae_metric: "ae_error"}
    )
    prototype_data = (
        target_prot_results.loc[
            target_prot_results["model"].eq(model),
            ["dataset", prototype_metric],
        ]
        .rename(columns={prototype_metric: "prototype_error"})
    )

    if prototype_data.empty:
        raise ValueError(f"No results found for model {model!r}.")

    # Avoid silently combining multiple results for the same dataset.
    if ae_data["dataset"].duplicated().any():
        raise ValueError("ae_metrics must contain one row per dataset.")
    if prototype_data["dataset"].duplicated().any():
        raise ValueError("Filter target_prot_results to one row per dataset–model.")

    data = ae_data.merge(
        prototype_data, on="dataset", how="inner", validate="one_to_one"
    )
    data = data[
        np.isfinite(data["ae_error"]) & np.isfinite(data["prototype_error"])
    ]

    if data.empty:
        raise ValueError("No matching datasets with valid errors.")

    fig, ax = plt.subplots(figsize=figsize, layout="constrained")

    ax.scatter(
        data["ae_error"], data["prototype_error"],
        s=point_size, color=color, alpha=0.8,
        edgecolors="white", linewidths=0.5, zorder=3,
    )

    # # Add tendency line
    # m, b = np.polyfit(data["ae_error"], data["prototype_error"], 1)
    # ax.plot(
    #     data["ae_error"], m * data["ae_error"] + b,
    #     color = "darkred", linestyle="--", linewidth=1.5, zorder=2,
    # )

    # Replace with your data
    x = np.asarray(data['ae_error'], dtype=float)
    y = np.asarray(data['prototype_error'], dtype=float)

    weights = np.ones(len(x))

    # Downweight the rightmost point
    idx = np.argmax(x)
    weights[idx] = 0.1  # 1 = normal; 0 = ignored

    coefficients = np.polyfit(x, y, deg=1, w=weights)

    x_fit = np.linspace(x.min(), x.max(), 300)
    y_fit = np.polyval(coefficients, x_fit)

    ax.plot(x_fit, y_fit, color="darkred")

    # for row in data.itertuples(index=False):
    #     ax.annotate(
    #         str(row.dataset), (row.ae_error, row.prototype_error),
    #         xytext=(4, 1), textcoords="offset points",
    #         fontsize=label_fontsize,
    #     )

    # ax.set_xlabel(f"AE reconstruction {ae_metric.upper()}")
    # ax.set_ylabel(f"Average prototype {prototype_metric.upper()}")
    # ax.set_title(model)

    # ax.set_axisbelow(True)
    # ax.grid(linestyle="--", linewidth=0.7, alpha=0.35)

    return fig, ax, data
    

if __name__ == '__main__':

    # 1. Loading the results for all the seeds + concatenating them

    base_results_path = os.path.join(configs.folders.results, 'evaluation', '01_ae_reconstruction')

    ae_metrics, clf_metrics = pd.DataFrame(), pd.DataFrame()
    for seed in SEEDS:
        results_path = os.path.join(base_results_path, f'seed_{seed}')
        # loading the individual seed results
        ae_metrics_aux = pd.read_csv(os.path.join(results_path, 'ae_metrics.csv'))
        clf_metrics_aux = pd.read_csv(os.path.join(results_path, 'clf_metrics.csv'))
        ae_metrics_aux['seed'] = seed
        clf_metrics_aux['seed'] = seed
        # concatenating them
        ae_metrics = pd.concat([ae_metrics, ae_metrics_aux], axis=0)
        clf_metrics = pd.concat([clf_metrics, clf_metrics_aux], axis=0)
    # Removing the spark tests dataset from the comparisons - we are only focused on the 46 UCR datasets
    ae_metrics = ae_metrics[ae_metrics['dataset'] != 'sparktests']
    clf_metrics = clf_metrics[clf_metrics['dataset'] != 'sparktests']

    # Compute, per seed, the pooled fidelity and correctness metrics after removing the spark tests dataset
    pooled_fid_metrics_wo_spark_tests = clf_metrics.groupby(['seed', 'model']).agg(
        macro_fidelity = ('fidelity', 'mean'),
        macro_correctness = ('correctness', 'mean'),
        no_preds = ('no_preds', 'sum'),
        no_clf_aligned_preds = ('no_clf_aligned_preds', 'sum'),
        no_correct_preds = ('no_correct_preds', 'sum'),
    ).reset_index()
    pooled_fid_metrics_wo_spark_tests['pooled_fidelity'] = (
        pooled_fid_metrics_wo_spark_tests['no_clf_aligned_preds']
        / pooled_fid_metrics_wo_spark_tests['no_preds']
    )
    pooled_fid_metrics_wo_spark_tests['pooled_correctness'] = (
        pooled_fid_metrics_wo_spark_tests['no_correct_preds']
        / pooled_fid_metrics_wo_spark_tests['no_preds']
    )

    # # Storing the results
    # ae_metrics.to_csv(os.path.join(base_results_path, 'ae_metrics_across_seeds.csv'), index = False)
    # clf_metrics.to_csv(os.path.join(base_results_path, 'clf_metrics_across_seeds.csv'), index = False)
    # pooled_fid_metrics_wo_spark_tests.to_csv(os.path.join(base_results_path, 'pooled_fidelity_metrics_across_seeds.csv'), index = False)


    # 2. Reconstruction error mean and std values

    # AE metrics
    overall_ae_metrics = ae_metrics.groupby(['dataset']).agg(
        mae = ('mae', 'mean'),
        mse = ('mse', 'mean'),
        rmse = ('rmse', 'mean'),
        r2 = ('r2', 'mean'),
        mae_std = ('mae', 'std'),
        mse_std = ('mse', 'std'),
        rmse_std = ('rmse', 'std'),
        r2_std = ('r2', 'std'),
    ).reset_index()
    # clf metrics
    overall_clf_metrics = clf_metrics[['dataset', 'model', 'fidelity', 'correctness', 'seed']].groupby(['dataset', 'model']).agg(
        fidelity = ('fidelity', 'mean'),
        correctness = ('correctness', 'mean'),
        fidelity_std = ('fidelity', 'std'),
        correctness_std = ('correctness', 'std'),
    ).reset_index()
    print('Overall classifier metrics:')
    print(overall_clf_metrics.round(3).head(10).to_markdown())
    # Pooled fidelity metrics (across seeds)
    overall_pooled_fid_metrics = pooled_fid_metrics_wo_spark_tests.groupby(['model']).agg(
        pooled_fidelity = ('pooled_fidelity', 'mean'),
        pooled_fidelity_std = ('pooled_fidelity', 'std'),
        macro_fidelity = ('macro_fidelity', 'mean'),
        macro_fidelity_std = ('macro_fidelity', 'std'),
        pooled_correctness = ('pooled_correctness', 'mean'),
        pooled_correctness_std = ('pooled_correctness', 'std'),
    ).reset_index()
    # Per-model summary across datasets (median/Q1/Q3/mean for fidelity & correctness)
    clf_summary_by_model = overall_clf_metrics.groupby('model').agg(
        n_datasets = ('dataset', 'nunique'),
        fidelity_median = ('fidelity', 'median'),
        fidelity_q1 = ('fidelity', lambda s: s.quantile(0.25)),
        fidelity_q3 = ('fidelity', lambda s: s.quantile(0.75)),
        fidelity_mean = ('fidelity', 'mean'),
        correctness_median = ('correctness', 'median'),
        correctness_q1 = ('correctness', lambda s: s.quantile(0.25)),
        correctness_q3 = ('correctness', lambda s: s.quantile(0.75)),
        correctness_mean = ('correctness', 'mean'),
    ).reindex(model_order).reset_index()
    print('Overall pooled classifier metrics:')
    print(overall_pooled_fid_metrics.round(3).to_markdown())
    print('Classifier fidelity & correctness summary by model:')
    print(clf_summary_by_model.round(3).to_markdown())

    # Storing these results
    overall_ae_metrics.to_csv(os.path.join(target_results_path, 'averaged_ae_metrics_across_seeds.csv'), index = False)
    overall_clf_metrics.to_csv(os.path.join(target_results_path, 'averaged_clf_metrics_across_seeds.csv'), index = False)
    overall_pooled_fid_metrics.to_csv(os.path.join(target_results_path, 'averaged_pooled_clf_metrics_across_seeds.csv'), index = False)
    clf_summary_by_model.to_csv(os.path.join(target_results_path, 'clf_summary_by_model.csv'), index = False)

    # Boxplots of std for classifications

    metrics_dict = dict(
        fidelity_std = 'Fidelity Std',
        correctness_std = 'Correctness Std',
        fidelity = 'Fidelity',
        correctness = 'Correctness'
    )

    for metric in metrics_dict.keys():
        fig, ax = plot_fidelity_boxplots(
            df = overall_clf_metrics,
            metric = metric,
            figsize = (8, 4),
            model_names = model_names,
            model_order = model_order,
            scatter_colors = plots.palettes.custom_palette,
            point_alpha = 0.55
        )
        if metric in ['fidelity', 'correctness']:
            ax.set_ylim([0.35, 1.05])
        ax.set_ylabel(metrics_dict[metric])
        fig.savefig(os.path.join(target_fig_path, f'baseline_ae_reconstructed_{metric}_boxplot.pdf'), dpi = 300, bbox_inches='tight')
        plt.close(fig)



    # 3. AE reconstruction error Vs. Prototype group errors
    # * real_prot_results - tested on the real dataset
    # * sobol_prot_results - tested on the sobol dataset

    real_prot_results, sobol_prot_results = pd.DataFrame(), pd.DataFrame()

    base_rep_results_path = os.path.join(configs.folders.results, 'evaluation', '02_group_specificity')
    for seed in SEEDS:
        rep_results_path = os.path.join(base_rep_results_path, f'seed_{seed}')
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
    overall_real_prot_results.to_csv(os.path.join(base_rep_results_path, 'averaged_real_prot_metrics_across_seeds.csv'), index = False)
    overall_sobol_prot_results.to_csv(os.path.join(base_rep_results_path, 'averaged_sobol_prot_metrics_across_seeds.csv'), index = False)
    overall_real_prot_results_std.to_csv(os.path.join(base_rep_results_path, 'averaged_real_prot_metrics_std_across_seeds.csv'), index = False)
    overall_sobol_prot_results_std.to_csv(os.path.join(base_rep_results_path, 'averaged_sobol_prot_metrics_std_across_seeds.csv'), index = False)


    # 4. Specificity analysis on the sobol and real test datasets

    TARGET_REP = 'median'
    metric_dict = dict(
        mae = 'MAE',
        mse = 'MSE',
        rmse = 'RMSE',
        smape = 'SMAPE'
    )
    
    for df, data_type in zip([overall_real_prot_results, overall_sobol_prot_results], ['real', 'sobol']):

        target_prot_results = df.copy()
        # Filtering to only the target representation we may want
        target_prot_results = target_prot_results[(target_prot_results['type'] == 'direct') & (target_prot_results['representation_type'] == TARGET_REP)]
        target_prot_results.drop(columns = ['type', 'representation_type'], inplace = True)

        dataset_counts = (
            target_prot_results.dropna(subset = ['mae', 'mse', 'rmse', 'smape'])
            .groupby("model")["dataset"]
            .nunique()
            .to_dict()
        )
        print(f'Number of datasets validated per model ({data_type}):')
        print(dataset_counts)

        spearman_df = pd.DataFrame()

        for target_metric in ['mae', 'mse', 'rmse']:

            for target_model in model_order:

                fig, ax, matched_data = plot_ae_vs_prototype(
                    overall_ae_metrics, target_prot_results, model = target_model,
                    ae_metric = target_metric, prototype_metric = target_metric,
                    color = plots.palettes.blue_palette[-2],
                    figsize = (8, 4),
                )

                ax.set_xlabel(f"AE reconstruction {metric_dict[target_metric]}")
                ax.set_ylabel(f"Average prototype {metric_dict[target_metric]}")

                fig.savefig(os.path.join(target_fig_path, f'ae_vs_prototype_{target_model}_{target_metric}_{data_type}_{len(matched_data)}.pdf'), dpi = 300, bbox_inches='tight')
                plt.close(fig)

                # Spearman analysis 
                correlation_data = matched_data[["ae_error", "prototype_error"]].dropna()
                n = len(correlation_data)
                if n < 2:
                    raise ValueError(f"At least 2 matched observations are required; found {n}.")

                pearson_result = pearsonr(
                    correlation_data["ae_error"],
                    correlation_data["prototype_error"],
                )
                spearman_result = spearmanr(
                    correlation_data["ae_error"],
                    correlation_data["prototype_error"],
                )

                aux_df = pd.DataFrame(dict(
                    model = [target_model],
                    metric = [target_metric],
                    n = [n],
                    pearson_r = [pearson_result.statistic],
                    pearson_p = [pearson_result.pvalue],
                    spearman_rho = [spearman_result.statistic],
                    spearman_p = [spearman_result.pvalue]
                ))
                spearman_df = pd.concat([spearman_df, aux_df], axis = 0, ignore_index = True)

        spearman_df.to_csv(os.path.join(target_results_path, f'spearman_analysis_ae_vs_prototype_{data_type}.csv'), index = False)




