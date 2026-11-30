"""
    Final script for DECODE-TS implementation, where for the prototype extracted groups, a multitude of prototype representations will be built and stored. These will then be used for all evaluation analyses in other scripts.
    As for the prototype representations, the following will be built:
        - Random sample from the group
        - Mean of the group
        - Median of the group
        - Medoid of the group
        - Spline fitted to the group with optimised hyperparameters (using the 08_spline_opt.py script)
"""

import numpy as np
import tqdm
import os
from decode_ts.utils import decode_data, load_configs, get_logger, handle_args, set_global_seed, load_processed_data
from munch import Munch
import joblib
import argparse
from decode_ts.tree_approx import SplineSegment
from sklearn.metrics import pairwise_distances
from keras.models import load_model
import numba as nb

@nb.njit(parallel=True, cache=True, fastmath=True)
def _row_sum_distances(X: np.ndarray, metric_mode: int) -> np.ndarray:
    """
    Computes row sums of pairwise distances in O(N) memory without allocating an (N, N) matrix.
    metric_mode: 0 for 'manhattan', 1 for 'euclidean'
    """
    n, T = X.shape
    row_sums = np.zeros(n, dtype=np.float64)

    for i in nb.prange(n):
        acc_row = 0.0
        for j in range(n):
            d = 0.0
            for t in range(T):
                diff = float(X[i, t]) - float(X[j, t])
                if metric_mode == 0:
                    d += abs(diff)
                else:
                    d += diff * diff

            if metric_mode == 1:
                acc_row += np.sqrt(d)
            else:
                acc_row += d

        row_sums[i] = acc_row

    return row_sums


def _medoid_sample(X: np.ndarray, metric: str = 'manhattan', max_candidates: int | None = 5000) -> np.ndarray:
    """
    Finds the medoid sample using an O(N) memory parallel Numba kernel.
    Optionally subsamples candidate medoids if N is extremely large (> 10k)
    to prevent O(N^2) CPU time.
    """
    n = X.shape[0]
    if n <= 1:
        return X[0]

    metric_map = {'manhattan': 0, 'euclidean': 1}
    if metric not in metric_map:
        raise ValueError(f"Unsupported metric: {metric}. Expected 'manhattan' or 'euclidean'.")

    # If the group is exceptionally large (e.g. 50k - 80k samples),
    # evaluating candidates against a representative subset saves minutes of CPU time
    if max_candidates is not None and n > max_candidates:
        rng = np.random.default_rng(42)
        candidate_idx = rng.choice(n, size=max_candidates, replace=False)
        X_sub = np.ascontiguousarray(X[candidate_idx], dtype=np.float64)
        row_sums = _row_sum_distances(X_sub, metric_map[metric])
        medoid_idx = candidate_idx[np.argmin(row_sums)]
        return X[medoid_idx]

    X_contig = np.ascontiguousarray(X, dtype=np.float64)
    row_sums = _row_sum_distances(X_contig, metric_map[metric])
    medoid_idx = np.argmin(row_sums)
    return X[medoid_idx]


def _mode_curve(data, n_bins = 'auto'):
    """
        Computes the mode of a set of samples by binning the data and finding the bin with the highest count. The mode is then approximated as the mean of the samples in that bin.
    """

    mode_values = np.empty(data.shape[1], dtype = np.float32)

    for t, values in enumerate(data.T):
        if values.min() == values.max():
            mode_values[t] = values[0]
            continue

        counts, edges = np.histogram(values, bins = n_bins)
        peak_bin = counts.argmax()
        mode_values[t] = (edges[peak_bin] + edges[peak_bin + 1]) / 2

    return mode_values    

# def _medoid_sample(X: np.ndarray, metric: str = 'manhattan'):
#     dists = pairwise_distances(X, metric = metric)
#     medoid_idx = np.argmin(np.sum(dists, axis = 1))
#     medoid_sample = X[medoid_idx]
#     return medoid_sample

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--seed", type=int, required=True, help = "Seed for reproducibility")
    parser.add_argument("-d", "--dataset", nargs = '+', help = "Whether to use a specific dataset or all", default = ['all'], type = str)
    parser.add_argument("-m", "--model", nargs = "+", help = "Whether to use a specific model or all", default = ['all'], type = str)

    return parser.parse_args()


if __name__ == '__main__':

    args = parse_args()
    set_global_seed(args.seed)

    # initial configs
    configs = load_configs()
    logger = get_logger(__file__, logs_dir = configs.folders.logs)

    # handle the arguments
    args = handle_args(args = args, configs = configs)

    logger.info(f"Script started with seed: {args.seed}")

    for ds_name in tqdm.tqdm(args.dataset, desc = 'Dataset'):

        logger.info(f"Processing dataset: {ds_name}")

        ##############################################################
        ################ 1. LOAD RELEVANT INFORMATION ################
        ##############################################################

        # autoencoder for decompressing the encoded datasets
        ae = load_model(os.path.join(configs.folders.models, ds_name.lower(), f"seed_{args.seed}", 'autoencoder.keras'))
        decoder = ae.get_layer('decoder')

        # Real + Sobol test data + Fit data
        _, _, _, _, real_testX, _ = load_processed_data(ds_name = ds_name, seed = args.seed, processed_data_path = configs.folders.data)
        sobol_testX_encoded = np.load(os.path.join(configs.folders.data, ds_name.lower(), f"seed_{args.seed}", f'sobol_encoded_dataset.npy'))
        sobol_testX = decode_data(decoder, sobol_testX_encoded)
        del ae, decoder

        # Prediction information for the two sets of data (with the group labels which is the most important)
        real_decode_ts_preds = joblib.load(os.path.join(configs.folders.results, "decode_ts_predictions",ds_name.lower(), f"seed_{args.seed}", "real_info.joblib"))
        sobol_decode_ts_preds = joblib.load(os.path.join(configs.folders.results, "decode_ts_predictions",ds_name.lower(), f"seed_{args.seed}", "sobol_info.joblib"))
        ess_decode_ts_preds = joblib.load(os.path.join(configs.folders.results, "decode_ts_predictions",ds_name.lower(), f"seed_{args.seed}", "ess_fit_info.joblib"))  # NOTE: just to retrieve the number of groups and the group labels for the fitting process, and given that the test sets may not have those

        # load the explanation model
        decode_ts_model = joblib.load(os.path.join(configs.folders.models, ds_name.lower(), f"seed_{args.seed}", "decode_ts", "decode_ts_model.joblib"))

        data_to_be_processed = Munch(
            real = Munch(
                data = real_testX,
                decode_ts_preds = real_decode_ts_preds
            ),
            sobol = Munch(
                data = sobol_testX,
                decode_ts_preds = sobol_decode_ts_preds
            )
        )

        # Load spline hyperparameters for the dataset (from the 08_spline_opt.py script)
        try:
            spline_hyperparams = joblib.load(os.path.join(configs.folders.optimisations, "spline_opt", ds_name.lower(), f"seed_{args.seed}", "spline_hyperparams.joblib"))
            default_params = False
        except Exception as e:
            logger.warning(f"Could not load spline hyperparameters for dataset {ds_name} and seed {args.seed}. Ensure that the 08_spline_opt.py script has been run. Error: {e}.\n Returning default hyperparameters")
            spline_hyperparams = Munch()
            spline_hyperparams.lin_seg_params = configs.spline_configs.lin_seg_configs
            spline_hyperparams.spline_params = configs.spline_configs.spline_configs
            default_params = True


        target_results_path = os.path.join(configs.folders.results, "prototype_representations", ds_name.lower(), f"seed_{args.seed}")
        os.makedirs(target_results_path, exist_ok = True)

        for data_type, data_info in data_to_be_processed.items():

            # placeholder for the results
            data_type_representations = Munch()
            individual_group_counts = Munch()

            for model_name in tqdm.tqdm(args.model, desc = 'Models', leave = False):            

                data_type_representations[model_name] = Munch()
                individual_group_counts[model_name] = Munch()

                ##############################################################
                ################ 2. SPECIFIC MODEL PROCESSING ################
                ##############################################################   

                if model_name not in data_info.decode_ts_preds.keys():
                    logger.warning(f"Model {model_name} not found in the predictions for dataset {ds_name} and data type {data_type}. Skipping.")
                    continue

                # Global representations for the entire model - median of the entire dataset for that model
                global_median_rep_aux = np.median(data_info.data, axis = 0)

                for group_combo, group_info in data_info.decode_ts_preds[model_name].items():

                    data_type_representations[model_name][group_combo] = Munch()
                    individual_group_counts[model_name][group_combo] = Munch()

                    logger.info(f"Processing group {group_combo} for model {model_name} and data type {data_type}")

                    # extract the predictions, corresponding data, and corresponding spline hyperparameters for the group
                    group_idxs, group_labels = group_info['sample_idxs'], group_info['group_labels']
                    group_samples = data_info.data[group_idxs]

                    # initialise the representations with nans, so that when I do the future analyses, I know that columns with zeros are the ones where no specific group representation was built!!
                    # retrieve, first, the number of original groups in the fit data
                    num_original_groups = len(np.unique(decode_ts_model[model_name][group_combo]['final_group_idxs']))
                    random_rep = np.full((num_original_groups, group_samples.shape[1]), np.nan)
                    mean_rep   = np.full((num_original_groups, group_samples.shape[1]), np.nan)
                    median_rep = np.full((num_original_groups, group_samples.shape[1]), np.nan)
                    medoid_rep = np.full((num_original_groups, group_samples.shape[1]), np.nan)
                    spline_rep = np.full((num_original_groups, group_samples.shape[1]), np.nan)
                    mode_rep   = np.full((num_original_groups, group_samples.shape[1]), np.nan)
                    per_class_median_rep = np.full((num_original_groups, group_samples.shape[1]), np.nan)
                    global_median_rep = np.full((num_original_groups, group_samples.shape[1]), np.nan)
                    individual_group_counts[model_name][group_combo] = np.zeros(num_original_groups, dtype = int)

                    # General representations per class label - median per class
                    per_class_median_rep_aux = np.median(group_samples, axis = 0)
                    # NOTE: for coding purposes, the global and class representations will be stored in the same structure as the individual group representations, but they will be the same for all groups (i.e. they are not specific to a group)

                    # Representations per individual group label
                    for label in np.unique(group_labels):   

                        if (
                            default_params
                            or model_name not in spline_hyperparams
                            or group_combo not in spline_hyperparams[model_name]
                            or label not in spline_hyperparams[model_name][group_combo]
                        ):
                            lin_seg_params = configs.spline_configs.lin_seg_configs
                            spline_params = configs.spline_configs.spline_configs
                        else:
                            hp = spline_hyperparams[model_name][group_combo][label]['hyperparams']
                            lin_seg_params, spline_params = hp.lin_seg_params, hp.spline_params
                        
                        # extract the samples only belonging to the specific label
                        label_samples = group_samples[group_labels == label]
                        individual_group_counts[model_name][group_combo][label] = label_samples.shape[0]

                        # compute the different representations possible for the group (default ones)
                        random_rep[label, :] = label_samples[np.random.choice(label_samples.shape[0])]
                        mean_rep[label, :] = np.mean(label_samples, axis = 0)
                        median_rep[label, :] = np.median(label_samples, axis = 0)
                        medoid_rep[label, :] = _medoid_sample(label_samples, metric = 'manhattan')
                        mode_rep[label, :] = _mode_curve(label_samples)
                        # compute the spline representation for the group
                        try:
                            spline = SplineSegment(original_data = label_samples)
                            spline.define_split_points(**lin_seg_params)
                            spline.create_splines(**spline_params)
                            spline_rep[label, :] = spline.predict()
                        except ValueError as e:
                            logger.warning(
                                f"Spline root split failed for dataset={ds_name}, data_type={data_type}, "
                                f"model={model_name}, group_combo={group_combo}, label={label} "
                                f"(n_samples={label_samples.shape[0]}): {e}. Retrying with min_diff=0.0."
                            )
                            try:
                                fallback_lin_seg_params = {**lin_seg_params, "min_diff": 0.0}
                                spline = SplineSegment(original_data = label_samples)
                                spline.define_split_points(**fallback_lin_seg_params)
                                spline.create_splines(**spline_params)
                                spline_rep[label, :] = spline.predict()
                            except Exception as fallback_e:
                                logger.error(
                                    f"Spline fallback also failed for dataset={ds_name}, data_type={data_type}, "
                                    f"model={model_name}, group_combo={group_combo}, label={label}: {fallback_e}. "
                                    f"Leaving spline representation as NaN."
                                )
                        # # compute the spline representation for the group
                        # spline = SplineSegment(original_data = label_samples)
                        # spline.define_split_points(**lin_seg_params)
                        # spline.create_splines(**spline_params)
                        # spline_rep[label, :] = spline.predict()
                        # Put also the other representations that are not specific to the group (i.e. the global median and the per-class median)
                        per_class_median_rep[label, :] = per_class_median_rep_aux
                        global_median_rep[label, :] = global_median_rep_aux

                    # Store all the different representations
                    data_type_representations[model_name][group_combo] = Munch(
                        random = random_rep,
                        mean = mean_rep,
                        median = median_rep,
                        medoid = medoid_rep,
                        spline = spline_rep,
                        mode = mode_rep,
                        per_class_median = per_class_median_rep,
                        global_median = global_median_rep
                    )

            # Store the representations for the specific data type
            joblib.dump(data_type_representations, os.path.join(target_results_path, f"{data_type}_representations.joblib"))
            joblib.dump(individual_group_counts, os.path.join(target_results_path, f"{data_type}_individual_group_counts.joblib"))
            logger.info(f"Finished processing all models for data type {data_type} and dataset {ds_name}.")

        logger.info(f"Finished processing dataset: {ds_name}.")

    logger.info("Finished script\n\n\n\n")