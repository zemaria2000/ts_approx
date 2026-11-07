"""
    Script that creates the prototype groupings per each individual dataset-baseline model combination
"""

import numpy as np
import os
import tqdm
from decode_ts.utils import load_configs, load_explanation_hyperparams, get_logger, set_global_seed, handle_args, decode_data, batch_predict, get_or_predict
from decode_ts.explanation_module import identify_boundary_samples, fit
from munch import Munch
import joblib
import argparse
import gc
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

    for ds_name in tqdm.tqdm(args.dataset, desc = 'Dataset'):

        logger.info(f"Processing dataset: {ds_name}")    
        
        # Loading all necessary information
        synth_encodedX = np.load(os.path.join(configs.folders.data, ds_name.lower(), f"seed_{args.seed}", f'ess_fit_encoded_dataset.npy')) 
        ae = load_model(os.path.join(configs.folders.models, ds_name.lower(), f"seed_{args.seed}", 'autoencoder.keras'))
        decoder = ae.get_layer('decoder')
        synthX = decode_data(decoder, synth_encodedX)
        exp_hyperparams = load_explanation_hyperparams(configs = configs, ds_name = ds_name, seed = args.seed)
        del ae, decoder

        target_path = os.path.join(configs.folders.models, ds_name.lower(), f"seed_{args.seed}", "decode_ts")
        os.makedirs(target_path, exist_ok = True)
        
        # Var initialisation for storage purposes
        explanation_info = Munch()
        synth_boundary_samples_info = Munch()

        for model_name in tqdm.tqdm(args.model, desc = 'Models', leave = False):

            # target_knn_model_path = os.path.join(configs.folders.models, ds_name.lower(), f"seed_{args.seed}", "exp_module")
            # os.makedirs(target_knn_model_path, exist_ok = True)

            explanation_info[model_name], synth_boundary_samples_info[model_name] = Munch(), Munch()
            logger.info(f'Processing black-box model {model_name} for dataset {ds_name}')

            # Load the black-box fitted model + label the synth dataset
            bb_model = joblib.load(os.path.join(configs.folders.models, ds_name.lower(), f"seed_{args.seed}", f"{model_name}.joblib"))
            # loading the predictions/predicting in batches to avoid memory issues
            ess_fit_preds_path = os.path.join(configs.folders.data, ds_name.lower(), f"seed_{args.seed}", f'ess_fit_preds.npz')
            synthY = get_or_predict(model = bb_model, model_name = model_name, X = synthX, npz_path = ess_fit_preds_path, batch_size = 5000)


            # Initially fit the KNN model to identify the boundary samples, and have a fitted knn instance that can be re-used (won't store it for now: it is a deterministic model, it will always output the same result, and can be easily/rapidly created)
            synth_boundary_samples_idx, synth_remaining_samples_idx, knn_ds_info, knn_model = identify_boundary_samples(
                    encoded_X = synth_encodedX,
                    labels = synthY,
                    min_proportion = float(configs.grouping_configs.min_proportion),
                    knn_kwargs = exp_hyperparams.knn_hyperparams
            )
            synth_boundary_samples_info[model_name] = Munch(
                    boundary_samples_idx = synth_boundary_samples_idx,
                    remaining_samples_idx = synth_remaining_samples_idx,
                    ds_info = knn_ds_info
            )      

            # run explanation framework
            explanation_info[model_name] = fit(
                configs = configs,
                ds_name = ds_name,
                synthX = synthX,
                seed = args.seed,
                knn_ds_info = knn_ds_info,
                explanation_hyperparams = exp_hyperparams
            )

            logger.info(f"Successfully created the prototype grouping base for model {model_name} and dataset {ds_name}")

            # storing it
            joblib.dump(synth_boundary_samples_info, os.path.join(target_path, f"synth_boundary_samples_info.joblib"))  # NOTE: recursievly storing to prevent losing previous results in a for loop
            joblib.dump(explanation_info, os.path.join(target_path, "decode_ts_model.joblib"))

            # Clearing memory
            del bb_model, synthY, knn_ds_info, knn_model
            gc.collect()

            logger.info(f"Successfully stored the prototype grouping base for dataset {ds_name} and model {model_name}")

        logger.info(f"Successfully created and stored the prototype grouping base for dataset {ds_name} and all models")

    logger.info(f"Successfully created and stored the prototype grouping base for all datasets and all models\n\n\n\n")

