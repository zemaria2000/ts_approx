"""
    Test number 2, focused on comparing the grouping ability of the fitted prototypes, conducting metric comparisons under 3 scenarios:
    1. Direct - Distances between one prototype representative and its group of samples
    2. Inner class - Distances between one prototype representative and the samples of the same class, but not in its group
    3. Outer class - Distances between one prototype representative and the samples of a different class, not in its group
    The goal is to see if the prototypes are able to group samples of the same class together
    This should also take as an input argument the seed, as it shuold run each individual test metrics separately. 
    Only at post processing level should I aggregate results from different seeds.
"""

import numpy as np
import pandas as pd
import os
import tqdm
from decode_ts.utils import load_configs, load_processed_data, set_global_seed, handle_args, encode_data, decode_data, get_logger
import argparse
from keras.models import load_model
from decode_ts.ess_sampler import sobol_sampling, ess_sampling
from decode_ts.metrics import reconstruction_error_metrics, spline_metrics
import joblib
import json
from munch import Munch

def weighted_nan_average(x, weights):
    values = x.to_numpy(dtype=float)
    weights = np.asarray(weights, dtype=float)

    if len(weights) != len(x):
        raise ValueError("Weights and values must have the same length.")

    if np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Weights must be finite and non-negative.")

    result = []

    for col_idx in range(values.shape[1]):
        col = values[:, col_idx]

        # Keep only valid values with positive weights
        valid = np.isfinite(col) & (weights > 0)
        valid_values = col[valid]
        valid_weights = weights[valid]

        if len(valid_values) == 0:
            result.append(np.nan)
        elif len(valid_values) == 1:
            result.append(valid_values[0])
        else:
            result.append(np.average(valid_values, weights = valid_weights))

    return pd.Series(result, index=x.columns)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--seed", type = int, required = True, help = "Seed for reproducibility")
    parser.add_argument("-d", "--dataset", nargs = '+', help = "Whether to use a specific dataset or all", default = ['all'], type = str)
    parser.add_argument("-m", "--model", nargs = "+", help = "Whether to use a specific model or all", default = ['all'], type = str)

    return parser.parse_args()


if __name__ == '__main__':

    configs = load_configs()
    log_dir = os.path.join(configs.folders.logs, 'evaluation')
    os.makedirs(log_dir, exist_ok = True)
    logger = get_logger(__file__, logs_dir = log_dir)
    logger.info("Script started")

    args = parse_args()
    set_global_seed(args.seed)

    # Some initial configs based on the given arguments
    args = handle_args(args, configs)

    target_results_path = os.path.join(configs.folders.results, 'evaluation', '02_group_specificity', f'seed_{args.seed}')
    os.makedirs(target_results_path, exist_ok = True)  

    # placeholders for results
    # to be defined

    all_overall_df = pd.DataFrame()     # Contains all results for every possible combinations
    avg_per_combo_df = pd.DataFrame()   # Averages results across single class combos
    avg_df = pd.DataFrame()             # Averages the previous results, to get a single value per possible combination

    logger.info("Script started")

    for ds_name in tqdm.tqdm(args.dataset, desc = 'Datasets'):

        logger.info(f"Processing dataset: {ds_name}")

        # Load all possible relevant information        
        try:
            # real and sobol test data
            _, _, _, _, testX, testY = load_processed_data(ds_name = ds_name.lower(), seed = args.seed, processed_data_path = configs.folders.data)
            encoded_sobolX = np.load(os.path.join(configs.folders.data, ds_name.lower(), f"seed_{args.seed}", f'sobol_encoded_dataset.npy')) 
            ae = load_model(os.path.join(configs.folders.models, ds_name.lower(), f"seed_{args.seed}", 'autoencoder.keras'))
            decoder = ae.get_layer('decoder')
            sobol_testX = decode_data(decoder, encoded_sobolX)

            # real and sobol predicted object
            real_decode_ts_preds = joblib.load(os.path.join(configs.folders.results, "decode_ts_predictions", ds_name.lower(), f"seed_{args.seed}", "real_info.joblib"))
            sobol_decode_ts_preds = joblib.load(os.path.join(configs.folders.results, "decode_ts_predictions", ds_name.lower(), f"seed_{args.seed}", "sobol_info.joblib"))

            # real and sobol different prototype group representations
            real_representations = joblib.load(os.path.join(configs.folders.results, "prototype_representations", ds_name.lower(), f"seed_{args.seed}", 'real_representations.joblib'))
            sobol_representations = joblib.load(os.path.join(configs.folders.results, "prototype_representations", ds_name.lower(), f"seed_{args.seed}", 'sobol_representations.joblib'))
            # real and sobol group sample counts
            real_group_counts = joblib.load(os.path.join(configs.folders.results, "prototype_representations", ds_name.lower(), f"seed_{args.seed}", 'real_individual_group_counts.joblib'))
            sobol_group_counts = joblib.load(os.path.join(configs.folders.results, "prototype_representations", ds_name.lower(), f"seed_{args.seed}", 'sobol_individual_group_counts.joblib'))

        except Exception as e:
            logger.warning(f"Dataset {ds_name} has not yet been fully processed. Error: {e}\nSkipping analysis for the dataset")
            continue

        logger.debug(f"Successfully loaded all relevant information for dataset {ds_name} with seed {args.seed}")

        data_to_be_processed = Munch(
            real = Munch(
                data = testX,
                prediction_object = real_decode_ts_preds,
                representations = real_representations,
                group_counts = real_group_counts
            ),
            sobol = Munch(
                data = sobol_testX,
                prediction_object = sobol_decode_ts_preds,
                representations = sobol_representations,
                group_counts = sobol_group_counts
            )
        )

        logger.debug(f"Processing data for dataset {ds_name} with seed {args.seed}")

        # NOTE: automatically processing all the data types (real and sobol) in a single loop, to avoid code duplication (code will be quite big...)
        for data_type, data_info in tqdm.tqdm(data_to_be_processed.items(), desc = 'Data types', leave = False):

            # aux variables for processing
            data = data_info.data
            prediction_object = data_info.prediction_object
            representations = data_info.representations
            group_counts = data_info.group_counts

            aux_average_class_combos_df = pd.DataFrame()
            
            for model_name in tqdm.tqdm(args.model, desc = 'Models', leave = False):

                if model_name not in representations.keys():
                    logger.warning(f"Model {model_name} not found in the predictions for dataset {ds_name} and data type {data_type}. Skipping.")
                    continue

                logger.debug(f"Processing model {model_name} for dataset {ds_name} and data type {data_type}")

                for group_combo in representations[model_name].keys():

                    # NOTE: group_combo is a tuple of the form (C1, C2) for instance. However, we only focus on the single class groups, whose length is 4 - (C,)
                    if len(group_combo) > 4:
                        continue

                    group_idxs = np.array(prediction_object[model_name][group_combo]['sample_idxs'])
                    other_class_idxs = np.setdiff1d(np.arange(len(data)), group_idxs)
                    group_data = data[group_idxs]
                    other_class_data = data[~other_class_idxs]
                    group_labels = np.array(prediction_object[model_name][group_combo]['group_labels'])
                    group_representations = representations[model_name][group_combo]
                    group_sample_count = group_counts[model_name][group_combo]
                    group_weights = dict(enumerate(group_sample_count))

                    # placeholders for the results + auxiliary variables
                    per_group_aux = pd.DataFrame()
                    per_group_avg_aux = pd.DataFrame()

                    # iterating over the different prototype representations
                    for rep_type, rep in group_representations.items():

                        # And doing so for each of the sample groups
                        for sample_group in range(len(group_sample_count)):

                            if group_sample_count[sample_group] == 0:
                                logger.warning(f"Group {group_combo} for model {model_name} and data type {data_type} has no samples in sample group {sample_group} for representation {rep_type}. Skipping.")
                                continue

                            # 3.1. Direct metrics
                            # NOTE: I will always have at least one group, meaning that these calculations will always be correct
                            group_samples = group_data[group_labels == sample_group]
                            direct_metrics = spline_metrics(rep[sample_group], group_samples)
                            direct_metrics['type'] = 'direct'
                            direct_metrics['group'] = sample_group
                            direct_metrics['representation_type'] = rep_type

                            # 3.2. Inner class metrics
                            # NOTE: in cases where there is only one group in the class, the inner_class_metrics returns a dict with nan values 
                            remaining_samples = group_data[group_labels != sample_group]
                            inner_class_metrics = spline_metrics(rep[sample_group], remaining_samples)
                            inner_class_metrics['type'] = 'inner_class'
                            inner_class_metrics['group'] = sample_group
                            inner_class_metrics['representation_type'] = rep_type

                            # 3.3. Different class metrics
                            # NOTE: In cases where the model only predicted one class, and other_class_data is empty, this will return a dict with nan values
                            different_class_metrics = spline_metrics(rep[sample_group], other_class_data)
                            different_class_metrics['type'] = 'different_class'
                            different_class_metrics['group'] = sample_group
                            different_class_metrics['representation_type'] = rep_type

                            # combine all metrics in an auxiliary dataframe
                            per_group_aux = pd.concat([
                                per_group_aux,
                                pd.DataFrame(direct_metrics, index = [0]),
                                pd.DataFrame(inner_class_metrics, index = [0]),
                                pd.DataFrame(different_class_metrics, index = [0])
                            ]).reset_index(drop = True)

                    min_cols = [col for col in per_group_aux if "min" in col]
                    max_cols = [col for col in per_group_aux if "max" in col]
                    avg_cols = [col for col in per_group_aux if col not in min_cols and col not in max_cols and col not in ['type', 'group', 'representation_type']]

                    # Getting the values 
                    min_vals = per_group_aux.groupby(['type', 'representation_type'])[min_cols].min()
                    max_vals = per_group_aux.groupby(['type', 'representation_type'])[max_cols].max()
                    avg_vals = (
                        per_group_aux.groupby(['type', 'representation_type'])[avg_cols]
                        .apply(lambda x: weighted_nan_average(
                            x, per_group_aux.loc[x.index, 'group'].map(group_weights).to_numpy()
                        ))
                    )

                    # combine all metrics in another auxiliary dataframe
                    per_group_avg_aux = pd.concat([min_vals, max_vals, avg_vals], axis = 1).reset_index()
                    per_group_avg_aux.insert(0, 'dataset', ds_name)
                    per_group_avg_aux.insert(1, 'data_type', data_type)
                    per_group_avg_aux.insert(2, 'model', model_name)
                    per_group_avg_aux.insert(3, 'group_combo', str(group_combo))
                    per_group_aux.insert(0, 'dataset', ds_name)
                    per_group_aux.insert(1, 'data_type', data_type)
                    per_group_aux.insert(2, 'model', model_name)
                    per_group_aux.insert(3, 'group_combo', str(group_combo))

                    aux_average_class_combos_df = pd.concat([aux_average_class_combos_df, per_group_avg_aux], ignore_index=True)
                    avg_per_combo_df = pd.concat([avg_per_combo_df, per_group_avg_aux], ignore_index=True)
                    all_overall_df = pd.concat([all_overall_df, per_group_aux], ignore_index=True)

                logger.debug(f"Successfully processed dataset {ds_name} and model {model_name}, with data type {data_type}.")

            ## Creating the final averaged df across all class combos
            # first, create the group combo wieghts, that is, the number of samples belonging to each specific model-identified class/boundary class
            group_combo_weights = {
                model: {combo: np.sum(counts) for combo, counts in model_counts.items()}
                for model, model_counts in group_counts.items()
            }
            df = aux_average_class_combos_df.copy()
            if not df.empty:
                # Assing those as weights for the 
                df['_weight'] = [
                    group_combo_weights[model][combo]
                    for model, combo in zip(df['model'], df['group_combo'])
                ]
                # grouping and conducting calculations     
                group_cols = ['dataset', 'data_type', 'model', 'type', 'representation_type']
                min_vals = df.groupby(group_cols)[min_cols].min()
                max_vals = df.groupby(group_cols)[max_cols].max()
                avg_vals = (
                    df.groupby(group_cols)[avg_cols]
                    .apply(lambda x: weighted_nan_average(
                        x, df.loc[x.index, '_weight'].to_numpy()
                    ))
                )
                final_df = pd.concat([min_vals, max_vals, avg_vals], axis=1).reset_index()
                # concatenating to the previous df
                avg_df = pd.concat([avg_df, final_df], ignore_index = True)

            logger.debug(f"Successfully processed dataset {ds_name} with data type {data_type} and all models")

        logger.info(f"Successfully processed all models under dataset {ds_name}\n")



    # Storing the final results, but separating them by data type
    for name, group_df in all_overall_df.groupby(['data_type']):
        group_df.to_csv(os.path.join(target_results_path, f'all_group_specificity_metrics_{name}.csv'), index = False)
    for name, group_df in avg_per_combo_df.groupby(['data_type']):
        group_df.to_csv(os.path.join(target_results_path, f'avg_per_combo_group_specificity_metrics_{name}.csv'), index = False)
    for name, group_df in avg_df.groupby(['data_type']):
        group_df.to_csv(os.path.join(target_results_path, f'avg_group_specificity_metrics_{name}.csv'), index = False)
            

    # Final results dataframe, where I will also be averaging across all class combos

    logger.info("Finished script\n\n\n")