"""
    Final script that tests the overall framework 
"""

import numpy as np
import pandas as pd
import os
from keras import callbacks
import yaml
from ts_approx.utils import load_configs, identify_boundary_samples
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
from ts_approx.utils import load_configs, load_ae_hyperparams, load_explanation_hyperparams
from ts_approx.explanation_module import *
from munch import Munch
import joblib


with open('datasets.yaml', 'r') as f:
    ds_list = Munch.fromDict(yaml.safe_load(f))
CONFIGS = load_configs()


if __name__ == '__main__':

    for ds_name in ds_list:

        results_path = os.path.join(CONFIGS.folders.results, 'methodology_tests', ds_name)
        fig_path = os.path.join(CONFIGS.folders.figures, 'methodology_tests', ds_name)
        os.makedirs(results_path, exist_ok = True)
        os.makedirs(fig_path, exist_ok = True)

        ################################################################
        ####################### LOAD HYPERPARAMS #######################
        ################################################################
        ae_hyperparams, ae_batch_size = load_ae_hyperparams(configs = CONFIGS, ds_name = ds_name)
        explanation_hyperparams = load_explanation_hyperparams(configs = CONFIGS, ds_name = ds_name)
        spline_configs = CONFIGS.spline_configs
            
        ################################################################
        ######################### 1. LOAD DATA #########################
        ################################################################
        
        train_df = pd.read_csv(os.path.join(CONFIGS.folders.data, ds_name, f'{ds_name}_TRAIN.tsv'), sep = '\t', header = None)
        test_df = pd.read_csv(os.path.join(CONFIGS.folders.data, ds_name, f'{ds_name}_TEST.tsv'), sep = '\t', header = None)
        data = np.concatenate((train_df.iloc[:, 1:].values, test_df.iloc[:, 1:].values), axis = 0)
        labels = np.concatenate((train_df.iloc[:, 0].values, test_df.iloc[:, 0].values), axis = 0)
        # Some basic pre-processing
        le = LabelEncoder()
        labels = le.fit_transform(labels)
        print(np.unique(labels, return_counts = True))

        ################################################################
        #################### 2. FIT BLACK-BOX MODEL ####################
        ################################################################

        bb_model = RocketClassifier(rocket_transform = 'minirocket', random_state = int(CONFIGS.general_configs.seed))
        bb_model.fit(data, labels)

        print('\nBlack-box model has been successfully fitted to the data. Performance on dataset (MCC):', MCC(labels, bb_model.predict(data)))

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

        # Plot history
        fig, ax = plt.subplots(figsize = (8, 6))
        ax.plot(history.history['loss'], label = 'Train Loss', color = plots.palettes.custom_palette[0])
        ax.plot(history.history['val_loss'], label = 'Val Loss', color = plots.palettes.custom_palette[2])
        ax.set_title('Training History')
        ax.set_xlabel('Epochs')
        ax.set_ylabel('Loss')
        ax.legend()
        fig.savefig(os.path.join(fig_path, f'training_history.pdf'), dpi = 300)

        # Plot reconstruction quality
        test_reconstructions = dr_model.predict(data)
        # Choose 3 random samples from the test set
        random_indices = np.random.choice(data.shape[0], size = 3, replace = False)
        fig, axes = plt.subplots(ncols = 3, figsize = (15, 5))
        for i, idx in enumerate(random_indices):
            axes[i].plot(data[idx], label = 'Original', color = plots.palettes.custom_palette[0])
            axes[i].plot(test_reconstructions[idx], label = 'Reconstruction', color = plots.palettes.custom_palette[2])
            axes[i].set_title(f'Sample {idx} - Class {labels[idx]}')
            axes[i].legend()
            axes[i].set_xlabel('Time Steps')
            axes[i].set_ylabel('Value')
        plt.tight_layout()
        fig.savefig(os.path.join(fig_path, f'2_reconstruction_quality.pdf'), dpi = 300)
        
        # Create the synthetic dataset
        synth_encodedX, synthY, init_indices = ess_sampler.generate_synth_dataset(
                                                        seed = int(CONFIGS.general_configs.seed),
                                                        n_samples = int(CONFIGS.synth_dataset_configs.n_samples),
                                                        n_original_samples = int(CONFIGS.synth_dataset_configs.n_original_samples)
                                                        )
        synthX = ess_sampler.decode_data(synth_encodedX)

        # Visual representation of the encoded space
        encodedX = encoder.predict(data)
        if ae_hyperparams.latent_dim == 2:
            fig, axes = plt.subplots(ncols = 2, figsize = (16, 5))
            # 1. Original samples in the encoded space
            sns.scatterplot(x = encodedX[:, 0], y = encodedX[:, 1], hue = labels, palette = plots.palettes.custom_palette, alpha = 0.6, ax = axes[0])
            axes[0].set_xlabel('Latent Dim. 1')
            axes[0].set_ylabel('Latent Dim. 2')
            axes[0].legend()
            axes[0].set_title('Original Training Samples in Encoded Space')
            # 2. Synthetic samples in the encoded space
            sns.scatterplot(x = synth_encodedX[:, 0], y = synth_encodedX[:, 1], hue = synthY, palette = plots.palettes.custom_palette, alpha = 0.6, ax = axes[1])
            axes[1].set_xlabel('Latent Dim. 1')
            axes[1].set_ylabel('Latent Dim. 2')
            axes[1].legend()
            axes[1].set_title('Synthetic Samples in Encoded Space')
            plt.tight_layout()

            fig.savefig(os.path.join(fig_path, f'3_encoded_space.pdf'), dpi = 300)
        

        ################################################################
        ################## 4. IDENTIFY SAMPLE GROUPS ###################
        ################################################################     

        synth_boundary_samples_idx, synth_remaining_samples_idx, synth_ds_info = identify_boundary_samples(
                                                                                        encoded_X = synth_encodedX, 
                                                                                        labels = synthY, 
                                                                                        min_proportion = float(CONFIGS.grouping_configs.min_proportion),
                                                                                        knn_kwargs = explanation_hyperparams.knn_hyperparams, 
                                                                                        )
        
        if ae_hyperparams.latent_dim == 2:

            fig, ax = plt.subplots(figsize = (10, 6))
            # Boundary samples
            sns.scatterplot(x = synth_encodedX[synth_boundary_samples_idx, 0], y = synth_encodedX[synth_boundary_samples_idx, 1], hue = synthY[synth_boundary_samples_idx], 
                            # label = 'Synthetic Samples', 
                            marker = 'o', 
                            s = 50, 
                            palette = [plots.palettes.custom_palette[i] for i in np.unique(labels[init_indices])],
                            ax = ax)
            # All other samples
            sns.scatterplot(x = synth_encodedX[synth_remaining_samples_idx, 0], y = synth_encodedX[synth_remaining_samples_idx, 1], hue = synthY[synth_remaining_samples_idx], 
                            # label = 'Synthetic Samples', 
                            marker = 'o', 
                            s = 10, 
                            palette = [plots.palettes.custom_palette[i] for i in np.unique(labels[init_indices])], 
                            alpha = 0.5,
                            ax = ax)
            ax.set_xlabel('Latent Dim 1')
            ax.set_ylabel('Latent Dim 2')
            fig.savefig(os.path.join(fig_path, f'4_boundary_samples.pdf'), dpi = 300)

        print("\nSynthetic sample generation has succesffuly finished\n")


        ################################################################
        #################### 5. EXPLANATION MODULE #####################
        ################################################################   

        overall_info = Munch()

        for class_combo, info in synth_ds_info.items():
            
            if len(class_combo) > 2:
                print(f"Class combo {class_combo} has more than 2 classes, skipping for now...")
                continue

            class_combo = tuple(int(x) for x in class_combo)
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
            top_paths, top_log_probs, top_probs = top_k_viterbi_paths(initial_probs = init_synth_transition_probs,
                                                                    transition_probs = synth_transition_probs,
                                                                    eps = float(CONFIGS.general_configs.eps),
                                                                    k_final = CONFIGS.explanation_configs.path_selection.n_viterbi_paths,
                                                                    prob_threshold = CONFIGS.explanation_configs.path_selection.prob_threshold)
            

            # 3. From these paths, select the N most diverse ones to be used as the "centroids"
            top_diverse_paths = select_n_diverse_paths(paths = top_paths, 
                                                    probs = top_probs,
                                                    w_dist = explanation_hyperparams.path_selection.w_dist, 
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
            final_top_paths, final_top_probs, final_top_chain_codes = top_diverse_paths[final_groups], top_probs[final_groups], top_diverse_paths_chain_codes[final_groups]
            final_corrected_groups = np.searchsorted(final_groups, corrected_groups)  # Will correct indexes to match the new number of groups!

            # 7. Creating the splines for each group
            group_splines = []
            group_splines_std = np.zeros((len(final_groups), combo_samples.shape[1]))
            for group in np.unique(final_corrected_groups):
                samples_in_group = combo_samples[final_corrected_groups == group]
                # Instantiate a new spline segment and create the "characteristical" path
                spline_seg = SplineSegment(samples_in_group)
                spline_seg.define_split_points(**spline_configs.lin_seg_configs)
                spline_seg.create_splines(**spline_configs.spline_configs)
                group_splines.append(spline_seg)
                # Compute also std
                group_splines_std[group] = np.std(samples_in_group, axis = 0)

            # 8. Storing the different information for the current combo
            overall_info[class_combo].sample_idxs = combo_samples_idx
            overall_info[class_combo].group_labels = final_corrected_groups
            overall_info[class_combo].base_info = Munch(
                base_paths = final_top_paths,
                base_probs = final_top_probs,
                base_chain_codes = final_top_chain_codes,
                y_bins = y_bins
            )
            overall_info[class_combo].spline_info = Munch(
                splines = group_splines,
                splines_std = group_splines_std
            )

            # 9. Plotting the different groups with their corresponding splines
            fig, ax = plt.subplots(nrows = len(np.unique(final_corrected_groups)), figsize = (10, 3*len(np.unique(final_corrected_groups))), sharey = True)
            for label in np.unique(final_corrected_groups):
                # Retrieve samples + spline predictions
                group_samples = combo_samples[final_corrected_groups == label]
                spline = group_splines[label]
                spline_preds = spline.predict()
                spline_std = group_splines_std[label]
                # Plot each sample
                for i, sample in enumerate(group_samples):
                    ax[label].plot(sample, color = plots.palettes.blue_palette[i%8], alpha = 0.5)
                # Plot spline + std
                ax[label].plot(spline.t, spline_preds, color = 'black', linewidth = 2, label = 'Spline Prediction')
                # ax[label].fill_between(spline.t, spline_preds - spline_std, spline_preds + spline_std, color = 'gray', alpha = 0.5, label = 'Spline Std Dev')
                ax[label].set_title(f'Group {label} - Class Combo {class_combo}')
                ax[label].legend()
            plt.tight_layout()
            fig.savefig(os.path.join(fig_path, f'5_synth_class_combo_{class_combo}_groups.pdf'), dpi = 300)


        ################################################################
        #################### 6. APPLY TO REAL DATA #####################
        ################################################################ 

        # NOTE: finally, we apply the group information that we gathered from the synthetic data to the original data, trying to see if we can assign real samples to the different groups that we have created. For this, we can follow many of the steps from the synthetic data generation process!

        # 1. Encode the original data
        original_boundary_samples_idx, original_remaining_samples_idx, original_ds_info = identify_boundary_samples(
                                                                                    encoded_X = encodedX, 
                                                                                    labels = labels, 
                                                                                    min_proportion = float(CONFIGS.grouping_configs.min_proportion),
                                                                                    knn_kwargs = explanation_hyperparams.knn_hyperparams, 
                                                                                    )
        
        for class_combo, info in original_ds_info.items():

            if len(class_combo) > 2:
                print(f"Class combo {class_combo} has more than 2 classes, skipping for now...")
                continue

            class_combo = tuple(int(x) for x in class_combo)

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

            # 6. Plotting the different groups with their corresponding base paths
            group_splines = overall_info[class_combo].spline_info.splines
            fig, ax = plt.subplots(nrows = len(np.unique(overall_info[class_combo].group_labels)), figsize = (10, 3*len(np.unique(overall_info[class_combo].group_labels))), sharey = True)
            for label in np.unique(overall_info[class_combo].group_labels):
                # Retrieve samples + spline predictions
                group_samples = combo_real_samples[groups == label]
                spline = group_splines[label]
                spline_preds = spline.predict()
                # Plot each sample
                for i, sample in enumerate(group_samples):
                    ax[label].plot(sample, color = plots.palettes.blue_palette[i%8], alpha = 0.5)
                # Plot spline + std
                ax[label].plot(spline.t, spline_preds, color = 'black', linewidth = 2, label = 'Spline Prediction')
                # ax[label].fill_between(spline.t, spline_preds - spline_std, spline_preds + spline_std, color = 'gray', alpha = 0.5, label = 'Spline Std Dev')
                ax[label].set_title(f'Group {label} - Class Combo {class_combo} - No. Samples: {group_samples.shape[0]}')
                ax[label].legend()
            plt.tight_layout()
            fig.savefig(os.path.join(fig_path, f'6_real_data_combo_{class_combo}_groups.pdf'), dpi = 300)


        # Store our final information
        joblib.dump(overall_info, os.path.join(results_path, 'overall_info.joblib'))