"""
    Script that will fit the baslines + assess their performance immediately on the test set
"""

import numpy as np
import pandas as pd
import yaml
from ts_approx.utils import load_configs, load_processed_data, get_logger, base_bb_models, load_baseline_hyperparams, set_global_seed, handle_args
from copy import deepcopy
from ts_approx.metrics import classification_metrics
import os
import joblib
from copy import deepcopy
import tqdm
import argparse

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--seed", type=int, required=True, help = "Seed for reproducibility")
    parser.add_argument("-d", "--dataset", nargs = '+', help = "Whether to use a specific dataset or all", default = ['all'], type = str)
    parser.add_argument("-m", "--model", nargs = "+", help = "Whether to use a specific model or all", default = ['all'], type = str)

    return parser.parse_args()


if __name__ == "__main__":

    args = parse_args()
    set_global_seed(args.seed)

    # initial configs
    configs = load_configs()
    logger = get_logger(__file__, logs_dir = configs.folders.logs)
    with open(os.path.join(configs.folders.data, 'final_datasets.yaml'), 'r') as f:
        ds_list = yaml.safe_load(f)
    model_dict = base_bb_models(seed = configs.general_configs.seed)
    model_list = list(model_dict.keys())

    # handle the arguments
    args = handle_args(args = args, configs = configs, ds_list = ds_list, model_list = model_list)        

    metrics_df = pd.DataFrame()
    results_path = os.path.join(configs.folders.results, 'baseline_metrics', f"seed_{args.seed}")
    os.makedirs(results_path, exist_ok = True)
    # Main loop through datasets
    for ds_name in tqdm.tqdm(args.dataset, desc = 'Dataset'):

        logger.info(f"Processing dataset: {ds_name}")

        model_path = os.path.join(configs.folders.models, ds_name, f'seed_{args.seed}')
        os.makedirs(model_path, exist_ok = True)

        # 1. load the processed data
        _, _, trainX, trainY, testX, testY = load_processed_data(ds_name, 
                                                                 args.seed,
                                                                 configs.folders.data)

        # 2. Load the fitted models and test them
        for model_name in tqdm.tqdm(args.model, desc = 'Model', leave = False):
            # logger.info(f"Testing model: {model_name}")
            # # Fit the model
            # bb_model = deepcopy(model_dict[model_name])
            # bb_model.fit(trainX, trainY)
            # logger.info(f"Finished fitting model: {model_name} on dataset: {ds_name}")
            # # Test the model on the testing dataset
            # preds = bb_model.predict(testX)
            # # Store the model
            # joblib.dump(bb_model, os.path.join(model_path, f"{model_name}.joblib"))
            bb_model = joblib.load(os.path.join(configs.folders.models, ds_name, f"seed_{args.seed}", f"{model_name}.joblib"))
            preds = bb_model.predict(testX)
            logger.info(f"Stored fitted model: {model_name} for dataset: {ds_name}")
            # Calculate some classification metrics for the model
            metrics_dict = classification_metrics(testY, preds)
            # Concatenate metrics
            local_metrics_df = pd.DataFrame(metrics_dict, index = [0])
            local_metrics_df.insert(0, 'dataset', ds_name)
            local_metrics_df.insert(1, 'model', model_name)
            metrics_df = pd.concat([metrics_df, local_metrics_df], axis = 0, ignore_index = True)
            metrics_df.to_csv(os.path.join(results_path, 'metrics.csv'), index = False)
            logger.info(f"Metrics for model: {model_name} on dataset: {ds_name}: {metrics_dict}\n")

        logger.info(f"Finished processing dataset: {ds_name}")

    logger.info("Script finished")