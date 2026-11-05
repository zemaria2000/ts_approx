"""
    After AE optimisation, it is possible to generate the expanded sets. Those will be:
    - ess_opt - dataset generated using ESS for optimisation of the framework's hyperparameters (smaller than the final explanation set)
    - ess_final - dataset generated using ESS for creating the final explanation set (larger than the optimisation set)
    - sobol_test - dataset generated using Sobol sequences for testing the framework's performance on unseen data (larger than the optimisation set)
"""

import numpy as np
import os
import tqdm
from decode_ts.utils import load_configs, load_processed_data, set_global_seed, handle_args, encode_data, decode_data, get_logger
import argparse
from keras.models import load_model
from decode_ts.ess_sampler import sobol_sampling, ess_sampling

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--seed", type=int, required=True, help = "Seed for reproducibility")
    parser.add_argument("-d", "--dataset", nargs = '+', help = "Whether to use a specific dataset or all", default = ['all'], type = str)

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

        # base info
        target_data_path = os.path.join(configs.folders.data, ds_name, f'seed_{args.seed}')
        model_path = os.path.join(configs.folders.models, ds_name, f'seed_{args.seed}')

        # Load the real data
        X, y, _, _, _, _ = load_processed_data(ds_name, args.seed, configs.folders.data)
        # Load the fitted autoencoder
        ae = load_model(os.path.join(model_path, 'autoencoder.keras'))
        encoder, decoder = ae.get_layer('encoder'), ae.get_layer('decoder')
        logger.debug(f"Loaded autoencoder for dataset: {ds_name}")
        
        target_data_path = os.path.join(configs.folders.data, ds_name, f'seed_{args.seed}')

        ####################################################
        ################### ESS datasets ###################
        ####################################################
        # ess_opt - smaller variation for optimisation of the framework's hyperparameters
        # ess_fit - larger variation for creating the final explanation set

        # Encode the training data
        encoded_X = encode_data(encoder, X)

        for ess_type in ['ess_opt', 'ess_fit']:

            n_samples = configs.synth_ds_sizes[ess_type]
            n_back_samples = int(0.01*n_samples)
            if ess_type == 'ess_opt': 
                seed = args.seed + 1
            else:
                seed = args.seed

            # Generate the ESS dataset
            encoded_ess_dataset, _ = ess_sampling(encoded_X = encoded_X,
                                       n_background_samples = n_back_samples,
                                       n_samples = n_samples,
                                       background_method = 'random',
                                       seed = seed)
            ess_dataset = decode_data(decoder, encoded_ess_dataset)
            logger.debug(f"Generated {ess_type} dataset for dataset {ds_name} with {n_samples} samples.")

            # store the ESS dataset
            np.savez(os.path.join(target_data_path, f"{ess_type}_dataset.npz"), 
                     synthX = ess_dataset, 
                     synth_encodedX = encoded_ess_dataset,
                     allow_pickle = True)

            logger.info(f"Stored {ess_type} dataset for dataset: {ds_name}.")


        ####################################################
        ################### Sobol dataset ##################
        ####################################################

        # Generate the Sobol dataset
        encoded_sobol_dataset = sobol_sampling(encoded_X = encoded_X,
                                               n_samples = 1000,
                                               seed = args.seed)
        sobol_dataset = decode_data(decoder, encoded_sobol_dataset)
        logger.debug(f"Generated Sobol dataset for dataset {ds_name} with 1000 samples.")

        # store the Sobol dataset
        np.savez(os.path.join(target_data_path, f"sobol_dataset.npz"), 
                 synthX = sobol_dataset, 
                 synth_encodedX = encoded_sobol_dataset,
                 allow_pickle = True)

        logger.info(f"Stored Sobol dataset for dataset: {ds_name}.")

    logger.info("Script finished\n\n\n\n")
    
