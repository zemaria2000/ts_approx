"""
    Test number 3. When using the simplified representations, whether through the spline format, or still using the prototype groups base representations (mean, median, and so on), assess if the black-box model predictions are still preserved. That is, the representation should be assigned the correct label by the black-box model!
"""

import numpy as np
import pandas as pd
from decode_ts.utils import load_configs, load_processed_data, base_bb_models, get_logger, encode_data, decode_data, handle_args, set_global_seed
from decode_ts.explanation_module import *
from sklearn.metrics import matthews_corrcoef as mcc
from sklearn.metrics import accuracy_score
import argparse
import joblib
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
    log_dir = os.path.join(configs.folders.logs, 'evaluation')
    os.makedirs(log_dir, exist_ok = True)
    logger = get_logger(__file__, logs_dir = log_dir)

    # handle the arguments
    args = handle_args(args = args, configs = configs)

    df = pd.DataFrame()
    target_path = os.path.join(configs.folders.results, 'evaluation', '03_prediction_preservation', f"seed_{args.seed}")
    os.makedirs(target_path, exist_ok = True)
    
    for ds_name in tqdm.tqdm(args.dataset, desc = 'Dataset'):

        logger.info(f"Processing dataset {ds_name} for seed {args.seed}")    

        try:
            # Loading all necessary information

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

        except Exception as e:
            logger.error(f"Error while loading information for dataset {ds_name} with seed {args.seed}: {e}")
            continue

        logger.debug(f"Successfully loaded all necessary information for dataset {ds_name}")

        # Filtering the data to be processed, to make it easier to loop through and store the results
        data_to_be_processed = Munch(
            real = Munch(
                representations = real_representations
            ),
            sobol = Munch(
                representations = sobol_representations
            )
        )


        for data_type, representation_dict in tqdm.tqdm(data_to_be_processed.items(), desc = 'Data types', leave = False):

            logger.debug(f"Processing {data_type} data")

            representations = representation_dict.representations

            preds = Munch()
            concat_preds = Munch()
            
            for model_name in tqdm.tqdm(args.model, desc = 'Models', leave = False):

                if model_name not in representations.keys():
                    logger.warning(f"Model {model_name} not found in the predictions for dataset {ds_name} and data type {data_type}. Skipping.")
                    continue
                # load the black-box model
                bb_model = joblib.load(os.path.join(configs.folders.models, ds_name.lower(), f"seed_{args.seed}", f"{model_name}.joblib"))
                logger.debug(f"Processing model: {model_name} for dataset {ds_name} and data type {data_type}")

                preds[model_name] = Munch()
                
                # Looping through all the different class combos
                for group_combo in representations[model_name].keys():

                    # Only sticking with the class combos for certain classes
                    if len(str(group_combo)) > 4:
                        continue
                    rep_class = int(group_combo[1])
                    preds[model_name][rep_class] = Munch()
                    
                    group_representations = representations[model_name][group_combo]
                    
                    for rep_type, rep in group_representations.items():

                        preds[model_name][rep_class][rep_type] = Munch()

                        # Drop possible arrays with nan values (which can happen in each representation, if no group is assigned with them)
                        rep = rep[~np.isnan(rep).any(axis = 1)]
                        # Make predictions with the black-box model on these
                        rep_preds = bb_model.predict(rep)
                        # Original representation class
                        rep_class_array = np.repeat(rep_class, len(rep_preds))
                        # adding it to the respective dictionary
                        preds[model_name][rep_class][rep_type]['rep_preds'] = rep_preds
                        preds[model_name][rep_class][rep_type]['rep_class'] = rep_class_array

                # Per individual model, concatenate all the predictions and the original representation classes, making it easier to compute the metrics
                # concat_preds[model_name] = Munch()
                rep_types = {rep_type
                    for rep_class in preds[model_name]
                    for rep_type in preds[model_name][rep_class]
                }
                for rep_type in rep_types:

                    rep_preds_list = []
                    rep_class_list = []

                    for rep_class, class_data in preds[model_name].items():
                        if rep_type not in class_data:
                            continue
                        rep_preds_list.append(class_data[rep_type]['rep_preds'])
                        rep_class_list.append(class_data[rep_type]['rep_class'])
                    # concat_preds[model_name][rep_type] = Munch(
                    #     rep_preds = np.concatenate(rep_preds_list),
                    #     rep_class = np.concatenate(rep_class_list)
                    # )
                    rep_preds_array = np.concatenate(rep_preds_list)
                    rep_class_array = np.concatenate(rep_class_list)

                    # Calculating important metrics
                    n_correct_preds = np.sum(rep_preds_array == rep_class_array)
                    n_total_preds = len(rep_preds_array)
                    acc = accuracy_score(rep_class_array, rep_preds_array)

                    # Storing those metrics in a dataframe, to be saved later
                    aux_df = pd.DataFrame({
                        'data_type': [data_type],
                        'dataset': [ds_name],
                        'model': [model_name],
                        'representation_type': [rep_type],
                        'n_correct_preds': [n_correct_preds],
                        'n_total_preds': [n_total_preds],
                        'accuracy': [acc]
                    })
                    df = pd.concat([df, aux_df], axis = 0, ignore_index = True)

                logger.debug(f"Finished processing representation {rep_type} for model {model_name} and dataset {ds_name}")

        logger.info(f"Finished processing dataset {ds_name} for seed {args.seed}\n")

    # Final additional analysis, where I group the results per model_name-representation_type, and create a global pooled accuracy metric, that summarises the results for all possible datasets
    pooled_df = df.groupby(['model', 'representation_type', 'data_type'], as_index = False)[['n_correct_preds', 'n_total_preds']].sum()
    pooled_df['pooled_accuracy'] = pooled_df['n_correct_preds'] / pooled_df['n_total_preds']
    pooled_df.rename(columns = {'n_correct_preds': 'pooled_n_correct_preds', 'n_total_preds': 'pooled_n_total_preds'}, inplace = True)

    # Storing the final results, but separating them by data type
    for name, group_df in df.groupby(['data_type']):
        group_df.to_csv(os.path.join(target_path, f'prediction_preservation_{name}.csv'), index = False)
    for name, group_df in pooled_df.groupby(['data_type']):
        group_df.to_csv(os.path.join(target_path, f'pooled_prediction_preservation_{name}.csv'), index = False)

    logger.info(f"Finished processing all datasets for seed {args.seed}.\n\n\n")