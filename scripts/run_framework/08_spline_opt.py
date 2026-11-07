"""
    Script for conducting spline optimisation on the prototype groupings per each individual dataset-baseline model combo
"""

import numpy as np
import tqdm
import os
import yaml
from decode_ts.utils import decode_data, load_configs, get_logger, handle_args, set_global_seed
from munch import Munch
import joblib
import argparse
from decode_ts.opt.spline_opt import run_optimisation
from keras.models import load_model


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

        ae = load_model(os.path.join(configs.folders.models, ds_name.lower(), f"seed_{args.seed}", 'autoencoder.keras'))
        decoder = ae.get_layer('decoder')
        # optimisation set (the ess fit set)
        essX_encoded = np.load(os.path.join(configs.folders.data, ds_name.lower(), f"seed_{args.seed}", f'ess_fit_encoded_dataset.npy'))
        essX = decode_data(decoder, essX_encoded)
        del ae, decoder

        # load results for the ess fit set (from the 07_test_proto_groups.py script)
        decode_ts_preds = joblib.load(os.path.join(configs.folders.results, "decode_ts_predictions", ds_name.lower(), f"seed_{args.seed}", "ess_fit_info.joblib"))
        spline_hyperparams = Munch()

        for model_name in tqdm.tqdm(args.model, desc = 'Models', leave = False):

            ##############################################################
            ################ 2. SPECIFIC MODEL PROCESSING ################
            ##############################################################           

            if model_name not in decode_ts_preds.keys():
                logger.warning(f"Model {model_name} not found in the explanation model for dataset {ds_name}. Skipping...")
                continue
            logger.info(f"Processing model: {model_name}")

            # specific explanation info object for the current model
            explanation_info = decode_ts_preds[model_name]

            # Running the optimisations
            spline_hyperparams[model_name] = run_optimisation(
                explanation_info = explanation_info,
                data = essX,
                seed = args.seed,
                n_trials = int(configs.spline_opt_configs.n_trials), 
                patience = int(configs.spline_opt_configs.patience),
                logger = logger
            )
            logger.info(f"Finished optimising splines for model: {model_name}")

        # storing the optimisation hyperparams for the splines
        target_path = os.path.join(configs.folders.optimisations, 'spline_opt', ds_name, f"seed_{args.seed}")
        os.makedirs(target_path, exist_ok = True)
        joblib.dump(spline_hyperparams, os.path.join(target_path, "spline_hyperparams.joblib"))

        logger.info(f"Finished processing dataset: {ds_name}.")

    logger.info("Script finished.\n\n\n\n")