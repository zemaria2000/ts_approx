"""
    Testing the prototype grouping ability - creating the group distributions, for them to then be evaluated. The goal is to just save the pred_info object, based on what was saved as the explanation_info object (I already saved it for all models in the same .joblib file)
"""

import numpy as np
import pandas as pd
from decode_ts.utils import get_or_predict, load_configs, load_explanation_hyperparams, set_global_seed, get_logger, handle_args, load_processed_data, decode_data, batch_predict
from decode_ts.explanation_module import identify_boundary_samples, predict
from munch import Munch
import joblib
import argparse
from keras.models import load_model
import os
import tqdm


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

    logger.info("Starting the testing of the prototype grouping ability")

    for ds_name in tqdm.tqdm(args.dataset, desc = 'Dataset'):

        ##############################################################
        ######## 1. LOAD RELEVANT INFORMATION FOR EXPLANATION ########
        ##############################################################

        logger.info(f"Processing dataset: {ds_name}")

        # autoencoder for decompressing the encoded datasets
        ae = load_model(os.path.join(configs.folders.models, ds_name.lower(), f"seed_{args.seed}", 'autoencoder.keras'))
        decoder = ae.get_layer('decoder')
        encoder = ae.get_layer('encoder')
        # ess fit data + sobol test data + real test data
        ess_fitX_encoded = np.load(os.path.join(configs.folders.data, ds_name.lower(), f"seed_{args.seed}", f'ess_fit_encoded_dataset.npy'))
        ess_fitX = decode_data(decoder, ess_fitX_encoded)
        sobol_testX_encoded = np.load(os.path.join(configs.folders.data, ds_name.lower(), f"seed_{args.seed}", f'sobol_encoded_dataset.npy'))
        sobol_testX = decode_data(decoder, sobol_testX_encoded)
        _, _, _, _, real_testX, _ = load_processed_data(ds_name = ds_name, seed = args.seed, processed_data_path = configs.folders.data)
        # load the explanation model
        decode_ts_model = joblib.load(os.path.join(configs.folders.models, ds_name.lower(), f"seed_{args.seed}", "decode_ts", "decode_ts_model.joblib"))
        # load the explanation hyperparams
        exp_hyperparams = load_explanation_hyperparams(configs = configs, ds_name = ds_name, seed = args.seed)
        # Create the encoded version of the real dataset
        real_testX_encoded = encoder.predict(real_testX, verbose = 0)

        target_results_path = os.path.join(configs.folders.results, "decode_ts_predictions", ds_name.lower(), f"seed_{args.seed}")
        os.makedirs(target_results_path, exist_ok = True)

        del ae, decoder, encoder

        sobol_info = Munch()
        real_info = Munch()
        ess_fit_info = Munch()

        for model_name in tqdm.tqdm(args.model, desc = 'Models', leave = False):

            ##############################################################
            ############### 2. LOAD SPECIFIC BB MODEL INFO ###############
            ##############################################################

            try:

                logger.info(f'Processing black-box model {model_name}')

                # load fitted black-box
                bb_model = joblib.load(os.path.join(configs.folders.models, ds_name.lower(), f"seed_{args.seed}", f"{model_name}.joblib"))
                # specifif target info object for model
                explanation_info = decode_ts_model[model_name]

                # Either simply predicting or retrieving the predictions for the datasets
                preds_path = os.path.join(configs.folders.data, ds_name.lower(), f"seed_{args.seed}")
                ess_fitY = get_or_predict(model = bb_model, model_name = model_name, X = ess_fitX, npz_path = os.path.join(preds_path, "ess_fit_preds.npz"), batch_size = 5000)
                sobol_testY = get_or_predict(model = bb_model, model_name = model_name, X = sobol_testX, npz_path = os.path.join(preds_path, "sobol_test_preds.npz"), batch_size = 5000)
                real_testY = get_or_predict(model = bb_model, model_name = model_name, X = real_testX, npz_path = os.path.join(preds_path, "real_test_preds.npz"), batch_size = 5000)


                ##############################################################
                ################## 3. CONDUCT EXPLANATIONS ###################
                ##############################################################

                # 3.0. ESS FIT DATASET 
                ess_fit_boundary_samples_idx, ess_fit_remaining_samples_idx, knn_ess_fit_ds_info, knn_model_ess_fit = identify_boundary_samples(
                        encoded_X = ess_fitX_encoded, 
                        labels = ess_fitY, 
                        min_proportion = float(configs.grouping_configs.min_proportion),
                        knn_kwargs = exp_hyperparams.knn_hyperparams, 
                    )  
                ess_fit_info[model_name] = Munch()
                ess_fit_info[model_name] = predict(
                    explanation_info = explanation_info,
                    configs = configs,
                    ds_name = ds_name,
                    X = ess_fitX,
                    explanation_hyperparams = exp_hyperparams,
                    knn_ds_info = knn_ess_fit_ds_info,
                    logger = logger
                )          
                logger.info(f"Successfully processed the ESS fit dataset for model {model_name} on dataset {ds_name}")

                # 3.1. SOBOL DATASET
                sobol_boundary_samples_idx, sobol_remaining_samples_idx, knn_sobol_ds_info, knn_model_sobol = identify_boundary_samples(
                        encoded_X = sobol_testX_encoded, 
                        labels = sobol_testY, 
                        min_proportion = float(configs.grouping_configs.min_proportion),
                        knn_kwargs = exp_hyperparams.knn_hyperparams, 
                    )  
                sobol_info[model_name] = Munch()
                sobol_info[model_name] = predict(
                    explanation_info = explanation_info,
                    configs = configs,
                    ds_name = ds_name,
                    X = sobol_testX,
                    explanation_hyperparams = exp_hyperparams,
                    knn_ds_info = knn_sobol_ds_info,
                    logger = logger
                )          
                logger.info(f"Successfully processed the Sobol dataset for model {model_name} on dataset {ds_name}")

                # 3.2. REAL DATASET
                real_boundary_samples_idx, real_remaining_samples_idx, knn_real_ds_info, knn_model_real = identify_boundary_samples(
                        encoded_X = real_testX_encoded, 
                        labels = real_testY, 
                        min_proportion = float(configs.grouping_configs.min_proportion),
                        knn_kwargs = exp_hyperparams.knn_hyperparams, 
                    )  
                real_info[model_name] = Munch()
                real_info[model_name] = predict(
                    explanation_info = explanation_info,
                    configs = configs,
                    ds_name = ds_name,
                    X = real_testX,
                    explanation_hyperparams = exp_hyperparams,
                    knn_ds_info = knn_real_ds_info,
                    logger = logger
                )    
                logger.info(f"Successfully processed the Real dataset for model {model_name} on dataset {ds_name}")

            except Exception as e:
                logger.error(f"Error processing model {model_name} for dataset {ds_name}: {e}")
                continue

        # Storing all the information in the results folder
        joblib.dump(sobol_info, os.path.join(target_results_path, f"sobol_info.joblib"))
        joblib.dump(real_info, os.path.join(target_results_path, f"real_info.joblib"))
        joblib.dump(ess_fit_info, os.path.join(target_results_path, f"ess_fit_info.joblib"))

        logger.info(f"Successfully processed and stored all information for dataset {ds_name}")

    logger.info("Successfully completed the testing of the prototype grouping ability for all datasets and models\n\n\n\n")



