"""
    Final script that tests the overall framework 
"""

import numpy as np
import pandas as pd
import os
from keras import callbacks, models
import yaml
from ts_approx.utils import load_configs, encode_data, decode_data
from ts_approx.plotting import Plots
from sktime.classification.kernel_based import RocketClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils import shuffle
from sklearn.metrics import matthews_corrcoef as MCC
from sklearn.preprocessing import LabelEncoder
from ts_approx.tree_approx import SplineSegment
import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
plots = Plots()
from ts_approx.ess_sampler import ESSSampler
from ts_approx.utils import load_configs, load_ae_hyperparams, load_explanation_hyperparams, load_processed_data
from ts_approx.explanation_module import *
from munch import Munch
import joblib
import argparse

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", help = "Whether to use a specific dataset or all", default = 'all')
    return parser.parse_args()

CONFIGS = load_configs()
# loading the datasets list
with open(os.path.join(CONFIGS.folders.processed_data, 'datasets_to_use.yaml'), 'r') as f:
    ds_list = yaml.safe_load(f)
args = parse_args()

if args.dataset != 'all':
    if args.dataset in ds_list:
        ds_list = [args.dataset]
    else:
        raise ValueError(f"Dataset {args.dataset} not found in the list of datasets to use. Please check the name and try again.")
        

if __name__ == '__main__':

    for ds_name in tqdm.tqdm(ds_list):

        tqdm.tqdm.write(f"\n\nStarting testing for dataset: {ds_name}")

        results_path = os.path.join(CONFIGS.folders.results, 'tests', ds_name.lower())
        fig_path = os.path.join(CONFIGS.folders.figures, 'tests', ds_name.lower())
        models_path = os.path.join(CONFIGS.folders.models, 'tests', ds_name.lower())
        os.makedirs(results_path, exist_ok = True)
        os.makedirs(fig_path, exist_ok = True)
        os.makedirs(models_path, exist_ok = True)

        ################################################################
        ####################### LOAD HYPERPARAMS #######################
        ################################################################
        ae_hyperparams, ae_batch_size = load_ae_hyperparams(configs = CONFIGS, ds_name = ds_name)
        explanation_hyperparams = load_explanation_hyperparams(configs = CONFIGS, ds_name = ds_name)
            
        ################################################################
        ######################### 1. LOAD DATA #########################
        ################################################################
        
        data, labels, _, _, _, _ = load_processed_data(ds_name = ds_name, processed_data_path = CONFIGS.folders.processed_data)
        real_min, real_max = np.max(data), np.min(data)
        tqdm.tqdm.write(f"Data for dataset {ds_name} has been successfully loaded. Data shape: {data.shape}, Labels shape: {labels.shape}, Class distribution: {np.bincount(labels)}")

        ################################################################
        #################### 2. FIT BLACK-BOX MODEL ####################
        ################################################################

        bb_model = RocketClassifier(rocket_transform = 'minirocket', random_state = int(CONFIGS.general_configs.seed))
        bb_model.fit(data, labels)
        # Store the bb_model
        joblib.dump(bb_model, os.path.join(models_path, 'bb_model.joblib'))

        tqdm.tqdm.write(f'Black-box model has been successfully fitted to the data. Performance on dataset (MCC): {MCC(labels, bb_model.predict(data)):.4f}')

        ################################################################
        ##################### 3. GENERATE SYNTH DS #####################
        ################################################################ 
        
        # Instantate our sampler
        ess_sampler = ESSSampler(X = data, 
                                y = labels,
                                bb_model = bb_model,
                                dr_model_name = 'sparse_ae',
                                seed = int(CONFIGS.general_configs.seed))
        
        # Fit the DR model
        fit_kwargs = dict(epochs = int(CONFIGS.encode_configs.fit_configs.epochs),
                        batch_size = ae_batch_size,
                        validation_split = float(CONFIGS.encode_configs.fit_configs.validation_split))
        dr_model, encoder, decoder, history = ess_sampler.fit_dr_approach(dr_kwargs = ae_hyperparams, fit_kwargs = fit_kwargs)
        print(f'\nDR model has been successfully fitted to the data. Final train loss: {history.history["loss"][-1]:.4f}, final val loss: {history.history["val_loss"][-1]:.4f}')
        print()
        # Store the dr_model (we can later extract once again the decoder/encoder by doing dr_model.get_layer('encoder') or dr_model.get_layer('decoder'))
        models.save_model(dr_model, os.path.join(models_path, 'dr_model.keras'))
        np.save(os.path.join(results_path, 'dr_history.npy'), np.vstack((history.history['loss'], history.history['val_loss'])))

        tqdm.tqdm.write(f"Autoencoder has been successfully fitted to the data.")
        
        # Create the synthetic dataset
        synth_encodedX, synthY, init_indices = ess_sampler.generate_synth_dataset(
                                                        seed = int(CONFIGS.general_configs.seed),
                                                        n_samples = int(CONFIGS.latent_space_synth_ds_sizes[ae_hyperparams.latent_dim]),
                                                        n_original_samples = int(CONFIGS.latent_space_synth_ds_sizes.n_background_samples)
                                                        )
        synthX = decode_data(decoder, synth_encodedX)
        np.savez(os.path.join(results_path, 'synthetic_dataset.npz'),
                 synth_encodedX = synth_encodedX,
                 synthX = synthX,
                 synthY = synthY)

        # Max and min values for plotting purposes
        synth_max = np.max(synthX)
        synth_min = np.min(synthX)

        tqdm.tqdm.write(f"Synthetic dataset has been successfully generated. Synth data shape: {synthX.shape}, Synth labels shape: {synthY.shape}, Class distribution: {np.bincount(synthY)}")

        # # Visual representation of the encoded space
        encodedX = encode_data(encoder, data)


        ################################################################
        ################## 4. IDENTIFY SAMPLE GROUPS ###################
        ################################################################     

        synth_boundary_samples_idx, synth_remaining_samples_idx, synth_ds_info, knn_model_synth = identify_boundary_samples(
                                                                                        encoded_X = synth_encodedX, 
                                                                                        labels = synthY, 
                                                                                        min_proportion = float(CONFIGS.grouping_configs.min_proportion),
                                                                                        knn_kwargs = explanation_hyperparams.knn_hyperparams, 
                                                                                        )
        np.savez(os.path.join(results_path, 'synth_boundary_samples_info.npz'),
                    boundary_samples_idx = synth_boundary_samples_idx,
                    remaining_samples_idx = synth_remaining_samples_idx,
                    )
        # Store the knn model for later use
        joblib.dump(knn_model_synth, os.path.join(models_path, 'knn_model_synth.joblib'))
        
        tqdm.tqdm.write("Synthetic sample generation has succesffuly finished")


        ################################################################
        #################### 5. EXPLANATION MODULE #####################
        ################################################################   

        overall_info = Munch()

        for class_combo, info in synth_ds_info.items():
            
            if len(class_combo) > 2:
                continue

            class_combo = tuple(int(x) for x in class_combo)
            class_combo = str(class_combo)
            overall_info[class_combo] = Munch()

            # Retrieve combo samples
            combo_samples_idx = info['indexes']
            combo_samples = synthX[combo_samples_idx]

            # 1. Discretize our sample domain 
            y_bins = create_position_grid(bounds = (np.min(combo_samples), np.max(combo_samples)),
                                        y_grid = explanation_hyperparams.discretization.y_grid,
                                        eps = float(CONFIGS.general_configs.eps))
            synthX_position_grid = assign_to_grid(samples = combo_samples,
                                                y_bins = y_bins)                                                        

            # 2. Compute the transition probabilities
            init_synth_transition_probs, synth_transition_probs = retrieve_path_probabilities(n_timesteps = combo_samples.shape[1],
                                                                                            position_grid = synthX_position_grid,
                                                                                            y_grid = explanation_hyperparams.discretization.y_grid)
            top_paths, top_log_probs = diverse_viterbi_paths(initial_probs = init_synth_transition_probs,
                                                                    transition_probs = synth_transition_probs,
                                                                    n_paths = explanation_hyperparams.path_selection.n_viterbi_paths,
                                                                    eps = float(CONFIGS.general_configs.eps),
                                                                    penalty = explanation_hyperparams.path_selection.penalty,
                                                                    show_progress = False)
            
            # 3. From these paths, select the N most diverse ones to be used as the "centroids"
            top_diverse_paths = select_n_diverse_paths_greedy(paths = top_paths, 
                                                    log_probs = top_log_probs,
                                                    w_dist = explanation_hyperparams.path_selection.w_dist, 
                                                    metric = explanation_hyperparams.path_selection.metric
                                                    )

            # 4. Auxiliary step to create chain code encodings for the samples + selected paths
            synthX_chain_codes = create_chain_code_encoding(samples = synthX_position_grid, deg = explanation_hyperparams.discretization.chain_code_deg)
            top_diverse_paths_chain_codes = create_chain_code_encoding(samples = top_diverse_paths,
                                                                    deg = explanation_hyperparams.discretization.chain_code_deg)
            
            # 5. Cluster each individual sample
            groups, distances = sample_grouping(base_paths = top_diverse_paths,
                                    base_chain_codes = top_diverse_paths_chain_codes,
                                    sample_paths = synthX_position_grid,
                                    sample_chain_codes = synthX_chain_codes,
                                    metric = explanation_hyperparams.grouping.metric,
                                    w_path_dist = explanation_hyperparams.grouping.w_dist)
            corrected_groups = correct_groups(groups = groups,
                                            n_base_paths = top_diverse_paths.shape[0],
                                            distances = distances,
                                            min_samples_per_group = explanation_hyperparams.grouping.min_samples_per_group)

            # 6. Correcting the groups
            # NOTE: the corrected groups DO NOT RETURN THE SAME NUMBER OF GROUPS AS THE BASE PATHS. Since the groups might have merged, we will most likely end up with less groups than base paths, and we need to filter that information!!
            final_groups = np.unique(corrected_groups)
            final_top_paths, final_top_log_probs, final_top_chain_codes = top_diverse_paths[final_groups], top_log_probs[final_groups], top_diverse_paths_chain_codes[final_groups]
            final_corrected_groups = np.searchsorted(final_groups, corrected_groups)  # Will correct indexes to match the new number of groups!

            # 7. Storing the different information for the current combo
            overall_info[class_combo].sample_idxs = combo_samples_idx
            overall_info[class_combo].group_labels = final_corrected_groups
            overall_info[class_combo].base_info = Munch(
                base_paths = final_top_paths,
                base_probs = final_top_log_probs,
                base_chain_codes = final_top_chain_codes,
                y_bins = y_bins
            )

        tqdm.tqdm.write("Explanation module has successfully finished for the synthetic data. Now applying the gathered information to the original data...")

        ################################################################
        #################### 6. APPLY TO REAL DATA #####################
        ################################################################ 

        # NOTE: finally, we apply the group information that we gathered from the synthetic data to the original data, trying to see if we can assign real samples to the different groups that we have created. For this, we can follow many of the steps from the synthetic data generation process!

        # 1. Encode the original data
        original_boundary_samples_idx, original_remaining_samples_idx, original_ds_info, knn_model_real = identify_boundary_samples(
                                                                                    encoded_X = encodedX, 
                                                                                    labels = labels, 
                                                                                    min_proportion = float(CONFIGS.grouping_configs.min_proportion),
                                                                                    knn_kwargs = explanation_hyperparams.knn_hyperparams, 
                                                                                    )
        joblib.dump(knn_model_real, os.path.join(models_path, 'knn_model_real.joblib'))

        for class_combo, info in original_ds_info.items():

            try:
                if len(class_combo) > 2:
                    continue

                class_combo = tuple(int(x) for x in class_combo)
                class_combo = str(class_combo)

                # 2. Extract the relevant information
                # for the real data
                combo_real_samples_idx = info['indexes']
                combo_real_samples = data[combo_real_samples_idx]
                # and for the synthetic data
                base_combo_paths = overall_info[class_combo].base_info.base_paths
                base_combo_chain_codes = overall_info[class_combo].base_info.base_chain_codes

                # 3. Discretize our domain - position and transition-wise
                base_y_bins = overall_info[class_combo].base_info.y_bins
                real_samples_position_grid = assign_to_grid(samples = combo_real_samples,
                                                        y_bins = base_y_bins)
                real_samples_chain_codes = create_chain_code_encoding(samples = real_samples_position_grid, deg = explanation_hyperparams.discretization.chain_code_deg)

                # 4. Assign each real sample to the closest group, following the same distance metric as before
                groups, distances = sample_grouping(base_paths = base_combo_paths,
                                        base_chain_codes = base_combo_chain_codes,
                                        sample_paths = real_samples_position_grid,
                                        sample_chain_codes = real_samples_chain_codes,
                                        metric = explanation_hyperparams.grouping.metric,
                                        w_path_dist = explanation_hyperparams.grouping.w_dist)
                # NOTE: Here, we will not correct the groups!!

                # 5. Storing also this real information in the overall info object
                overall_info[class_combo].real_data_info = Munch(
                    sample_idxs = combo_real_samples_idx,
                    sample_groups = groups,
                    sample_distances = distances
                )

            except Exception as e:
                tqdm.tqdm.write(f"Error processing class combo {class_combo} for dataset {ds_name}: {e}")
                continue

        # Store our final information
        joblib.dump(overall_info, os.path.join(results_path, 'overall_info.joblib'))

        tqdm.tqdm.write(f"Final testing for dataset {ds_name} has successfully finished. All the relevant information has been stored for later analysis and plotting.")