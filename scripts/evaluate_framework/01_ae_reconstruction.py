"""
    Test number 1, focused on benchmarking the reconstruction capability of the autoencoder models. This should also take as an input argument the seed, as it shuold run each individual test metrics separately. 
    Only at post processing level should I aggregate results from different seeds.
    There are 2 main tests I will conduct in here:
    - Compare reconstruction error between the original and reconstructed datasets, using typical regression metrics 
    - Compare classification preservation from the black-box models between the original and reconstructed datasets, using the fidelity metric
"""

import numpy as np
import pandas as pd
import os
import tqdm
from decode_ts.utils import load_configs, load_processed_data, set_global_seed, handle_args, encode_data, decode_data, get_logger
import argparse
from keras.models import load_model
from decode_ts.ess_sampler import sobol_sampling, ess_sampling
from decode_ts.metrics import reconstruction_error_metrics
import joblib
import json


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

    target_results_path = os.path.join(configs.folders.results, 'evaluation', '01_ae_reconstruction', f'seed_{args.seed}')
    os.makedirs(target_results_path, exist_ok = True)

    # placeholders for results
    ae_metrics_df, clf_metrics_df = pd.DataFrame(), pd.DataFrame()
    pooled_model_preds = dict(zip(args.model, [np.array([]) for _ in range(len(args.model))]))
    pooled_reconstruction_preds = dict(zip(args.model, [np.array([]) for _ in range(len(args.model))]))

    for ds_name in tqdm.tqdm(args.dataset, desc = 'Datasets'):

        logger.info(f"Processing dataset {ds_name} for seed {args.seed}")

        try:
            # Load the pre-processed data
            _, _, _, _, testX, testY = load_processed_data(ds_name = ds_name.lower(), seed = args.seed, processed_data_path = configs.folders.data)            
            # Load the optimised autoencoder
            ae = load_model(os.path.join(configs.folders.models, ds_name.lower(), f"seed_{args.seed}", 'autoencoder.keras'))
        except Exception as e:
            logger.error(f"Error while loading data or autoencoder for dataset {ds_name} with seed {args.seed}: {e}")
            continue
        logger.debug(f"Successfully loaded data and autoencoder for dataset {ds_name} with seed {args.seed}")

        # 1. Metrics for the autoencoder 
        logger.debug(f"Calculating reconstruction metrics for dataset {ds_name} with seed {args.seed}")

        # Create the reconstructed dataset
        reconstructed_testX = ae.predict(testX, verbose = 0)
        # calculate the reconstruction error metrics
        rec_metrics = reconstruction_error_metrics(testX, reconstructed_testX)     
        aux_metrics = pd.DataFrame(rec_metrics, index = [0]).round(4)
        aux_metrics.insert(0, 'dataset', ds_name)
        ae_metrics_df = pd.concat([ae_metrics_df, aux_metrics], ignore_index = True)

        # 2. Metrics for the black-box models

        for model_name in tqdm.tqdm(args.model, desc = 'Models', leave = False):

            try:
                # Load the black-box fitted model + label the test datasets
                bb_model = joblib.load(os.path.join(configs.folders.models, ds_name.lower(), f"seed_{args.seed}", f"{model_name}.joblib"))
            except Exception as e:
                logger.error(f"Error while loading black-box model {model_name} for dataset {ds_name} with seed {args.seed}: {e}")
                continue

            logger.debug(f"Successfully loaded black-box model {model_name} for dataset {ds_name} with seed {args.seed}")
            
            testY_pred = bb_model.predict(testX)
            reconstructed_testY_pred = bb_model.predict(reconstructed_testX)

            # number of preds Vs. number of correct preds & fidelity metric per dataset
            no_preds = len(testY_pred)
            no_correct_preds = np.sum(reconstructed_testY_pred == testY)
            no_clf_aligned_preds = np.sum(reconstructed_testY_pred == testY_pred)
            correctness = np.round(no_correct_preds / no_preds, 4)
            fidelity = np.round(no_clf_aligned_preds / no_preds, 4)

            # add metrics to dataframe
            aux_metrics = pd.DataFrame({'dataset': ds_name, 'model': model_name, 'no_preds': no_preds, 'no_correct_preds': no_correct_preds, 'no_clf_aligned_preds': no_clf_aligned_preds, 'fidelity': fidelity, 'correctness': correctness}, index = [0])
            clf_metrics_df = pd.concat([clf_metrics_df, aux_metrics], ignore_index = True)

            pooled_model_preds[model_name] = np.concatenate([pooled_model_preds[model_name], testY_pred])
            pooled_reconstruction_preds[model_name] = np.concatenate([pooled_reconstruction_preds[model_name], reconstructed_testY_pred])

            logger.debug(f"Metrics for dataset {ds_name} and model {model_name}: no_preds = {no_preds}, no_correct_preds = {no_correct_preds}, no_clf_aligned_preds = {no_clf_aligned_preds}, fidelity = {fidelity}, correctness = {correctness}")

            logger.debug(f"Finished processing model {model_name} for dataset {ds_name} with seed {args.seed}")

        # Save the metrics dataframe (recursively, after each dataset)
        ae_metrics_df.to_csv(os.path.join(target_results_path, 'ae_metrics.csv'), index = False)
        clf_metrics_df.to_csv(os.path.join(target_results_path, 'clf_metrics.csv'), index = False)

        logger.info(f"Finished processing dataset {ds_name}\n")

    # Compute the overall fidelity metric for each model, averaged across all datasets
    grouped = clf_metrics_df.groupby('model')[['no_preds', 'no_clf_aligned_preds']].sum()
    grouped['pooled_fidelity'] = grouped['no_clf_aligned_preds'] / grouped['no_preds']

    grouped.to_csv(os.path.join(target_results_path, 'pooled_fidelity_metrics.csv'), index = True)

    logger.info(f"Finished processing all datasets with seed {args.seed}.\n\n\n\n")




