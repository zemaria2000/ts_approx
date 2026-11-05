"""
    Test that applies the FULL PIPELINE to just a smaller sobol sampled dataset, directly here, to ensure that the pipeline is working. Moreover, it is a 2D latent-space test, meaning that the latent space is able to be visualised, aiding the comprehension of the pipeline's functionalities
"""

import numpy as np
import pandas as pd
import yaml
from decode_ts.utils import load_df, load_configs, load_processed_data, get_logger, base_bb_models, set_global_seed, handle_args
from decode_ts.preprocessing import preprocess
from copy import deepcopy
from decode_ts.metrics import classification_metrics
import os
import joblib
from copy import deepcopy
import tqdm
import argparse
from decode_ts.nn import build_sparse_ae
from decode_ts.ess_sampler import sobol_sampling, ess_sampling
from decode_ts.explanation_module import identify_boundary_samples, fit, predict
from decode_ts.plotting import Plots
plots = Plots()
import matplotlib.pyplot as plt
from munch import Munch
import seaborn as sns
from decode_ts.tree_approx import SplineSegment
from keras.models import load_model

SEED = 27
DS_NAME = 'italypowerdemand'
MODEL_NAME = 'rocket'



if __name__ == '__main__':

    set_global_seed(SEED)
    configs = load_configs()
    model_dict = base_bb_models(seed = SEED)

    with open(os.path.join(configs.folders.data, 'final_datasets_name_mapping.yaml'), 'r') as f:
        ds_name_mapping = yaml.safe_load(f)

    target_fig_path = os.path.join(configs.folders.figures, '2d_test')
    os.makedirs(target_fig_path, exist_ok = True)

    #####################################################################
    #################### PREPROCESS +  FIT BLACK-BOX ####################
    #####################################################################

    # Pre-process the dataset
    dfX, dfY = load_df(ds_name = ds_name_mapping.get(DS_NAME, DS_NAME), data_path = os.path.join(configs.folders.datasets, 'datasets'))
    data, labels, trainX, trainY, testX, testY = preprocess(data = dfX, 
                                                            labels = dfY, 
                                                            ds_name = DS_NAME,
                                                            seed = SEED, 
                                                            store_info = False)
    # Fit black-box
    bb_model = deepcopy(model_dict[MODEL_NAME])
    bb_model.fit(trainX, trainY)

    print('===============================')
    print('Black-box model trained successfully.')
    print('===============================')

    #####################################################################
    ########################## FIT AUTOENCODER ##########################
    #####################################################################
    
    # define ae hyperparams (manually)
    ae_hyperparams = dict(
        hidden_layers = [32, 16, 8],
        latent_dim = 2,
        activation = 'leaky_relu',
        dropout_rate = 0.0,
        l2_reg = 1e-4
    )
    ae, _, _ = build_sparse_ae(input_shape = (data.shape[1], ),
                               **ae_hyperparams)
    history = ae.fit(data, data, 
        epochs = 500,
        batch_size = 32,
        validation_split = 0.2,
        verbose = 1,
        shuffle = True,
    )

    fig, ax = plt.subplots(figsize = (6, 4))
    ax.plot(history.history['loss'], label = 'Train Loss', color = plots.palettes.custom_palette[0])
    ax.plot(history.history['val_loss'], label = 'Validation Loss', color = plots.palettes.custom_palette[2])
    ax.set_xlabel('Epochs')
    ax.set_ylabel('Loss')
    ax.legend()
    fig.savefig(os.path.join(target_fig_path, f'ae_training_loss.png'), dpi = 300, bbox_inches = 'tight')

    encoder, decoder = ae.get_layer('encoder'), ae.get_layer('decoder')

    print('===============================')
    print('Autoencoder trained successfully.')
    print('===============================')

    #####################################################################
    ########################## ESS DATASET GEN ##########################
    #####################################################################

    encodedX = encoder.predict(data)

    n_samples = 5000
    n_back_samples = 10
    encoded_ess_dataset, back_indices = ess_sampling(encoded_X = encodedX,
                                       n_background_samples = n_back_samples,
                                       n_samples = n_samples,
                                       seed = SEED
                                       )
    ess_dataset = decoder.predict(encoded_ess_dataset)
    ess_labels = bb_model.predict(ess_dataset)

    # plotting the labelled encoded dataset!
    fig, axes = plt.subplots(ncols = 2, figsize = (16, 5))
    # 1. Original samples in the encoded space
    sns.scatterplot(x = encodedX[:, 0], y = encodedX[:, 1], hue = labels, palette = plots.palettes.custom_palette, alpha = 0.6, ax = axes[0])
    sns.scatterplot(x = encodedX[back_indices, 0], y = encodedX[back_indices, 1], hue = labels[back_indices], palette = plots.palettes.red_palette, alpha = 1.0, ax = axes[1], marker = 'X', s = 100)
    axes[0].set_xlabel('Latent Dim. 1')
    axes[0].set_ylabel('Latent Dim. 2')
    # axes[0].legend()
    axes[0].set_title('Original Training Samples in Encoded Space')
    # 2. Synthetic samples in the encoded space
    sns.scatterplot(x = encoded_ess_dataset[:, 0], y = encoded_ess_dataset[:, 1], hue = ess_labels, palette = plots.palettes.custom_palette[0:2], alpha = 0.6, ax = axes[1])
    sns.scatterplot(x = encodedX[back_indices, 0], y = encodedX[back_indices, 1], palette = plots.palettes.red_palette, alpha = 1.0, ax = axes[1], marker = 'X', s = 100)
    axes[1].set_xlabel('Latent Dim. 1')
    axes[1].set_ylabel('Latent Dim. 2')
    axes[1].legend()
    axes[1].set_title('ESS Samples in Encoded Space')
    plt.tight_layout()


    fig.savefig(os.path.join(target_fig_path, f'synthetic_data_encoded_space.png'), dpi = 100)
    
    print('===============================')
    print('ESS dataset generated successfully.')
    print('===============================')

    #####################################################################
    ########################### FIT DECODE-TS ###########################
    #####################################################################

    # 1. Select hyperparams (default is enough)
    decode_ts_hyperparams = Munch()
    decode_ts_hyperparams.knn_hyperparams = configs.grouping_configs.knn_hyperparams
    decode_ts_hyperparams.discretization = configs.explanation_configs.discretization
    decode_ts_hyperparams.path_selection = configs.explanation_configs.path_selection
    decode_ts_hyperparams.grouping = configs.explanation_configs.grouping

    # 2. KNN boundary sample identification
    synth_boundary_samples_idx, synth_remaining_samples_idx, knn_ds_info, knn_model = identify_boundary_samples(
            encoded_X = encoded_ess_dataset,
            labels = ess_labels,
            min_proportion = float(configs.grouping_configs.min_proportion),
            knn_kwargs = decode_ts_hyperparams.knn_hyperparams
    )    

    # Plotting the boundary samples
    fig, ax = plt.subplots(figsize = (10, 6))
    # Boundary samples
    sns.scatterplot(x = encoded_ess_dataset[synth_boundary_samples_idx, 0], y = encoded_ess_dataset[synth_boundary_samples_idx, 1], hue = ess_labels[synth_boundary_samples_idx], 
                    # label = 'Synthetic Samples', 
                    marker = 'o', 
                    s = 50, 
                    palette = [plots.palettes.custom_palette[i] for i in np.unique(labels)],
                    ax = ax)
    # All other samples
    sns.scatterplot(x = encoded_ess_dataset[synth_remaining_samples_idx, 0], y = encoded_ess_dataset[synth_remaining_samples_idx, 1], hue = ess_labels[synth_remaining_samples_idx], 
                    # label = 'Synthetic Samples', 
                    marker = 'o', 
                    s = 10, 
                    palette = [plots.palettes.custom_palette[i] for i in np.unique(labels)], 
                    alpha = 0.5,
                    ax = ax)
    ax.set_xlabel('Latent Dim 1')
    ax.set_ylabel('Latent Dim 2')
    fig.savefig(os.path.join(target_fig_path, f'synthetic_data_boundary_samples.png'), dpi = 100)          


    # 3. Fit the decode_ts model
    decode_ts_model = fit(
        configs = configs,
        ds_name = DS_NAME,
        synthX = ess_dataset,
        seed = SEED,
        knn_ds_info = knn_ds_info,
        explanation_hyperparams = decode_ts_hyperparams
    )

    # 4. Conduct the predictions on the train dataset
    predictions = predict(
        explanation_info = decode_ts_model,
        configs = configs,
        ds_name = DS_NAME,
        X = ess_dataset,
        explanation_hyperparams = decode_ts_hyperparams,
        knn_ds_info = knn_ds_info,
        logger = None
    )            

    #####################################################################
    ###################### SPLINE REPRESENTATIONS #######################
    #####################################################################

    # default spline hyperparams
    spline_hyperparams = Munch()
    spline_hyperparams.lin_seg_params = configs.spline_configs.lin_seg_configs
    spline_hyperparams.spline_params = configs.spline_configs.spline_configs

    # building the spline representations for each group!
    representations = Munch()

    for group_combo, group_info in predictions.items():

        group_idxs, group_labels = group_info['sample_idxs'], group_info['group_labels']
        group_samples = ess_dataset[group_idxs]

        num_original_groups = len(np.unique(group_labels))
        spline_rep = np.full((num_original_groups, group_samples.shape[1]), np.nan)

        for label in np.unique(group_labels):

            label_samples = group_samples[group_labels == label]

            spline = SplineSegment(original_data = label_samples)
            spline.define_split_points(**spline_hyperparams.lin_seg_params)
            spline.create_splines(**spline_hyperparams.spline_params)
            spline_rep[label, :] = spline.predict()

        representations[group_combo] = spline_rep


    # Plotting groups + splines
    synth_max, synth_min = np.max(ess_dataset), np.min(ess_dataset)

    for class_combo in decode_ts_model.keys():

        if class_combo not in predictions.keys():
            continue
        
        # Retrieving the key information for the class - for synthetic and real dataset
        # Synth dataset
        y_bins = decode_ts_model[class_combo].y_bins
        predictions_group_labels = predictions[class_combo].group_labels
        predictions_original_group_labels = len(np.unique(predictions[class_combo]['group_labels']))
        predictions_samples_idx = predictions[class_combo].sample_idxs
        predictions_samples = ess_dataset[predictions_samples_idx]
        base_paths = decode_ts_model[class_combo].base_paths

        spline_representations = representations[class_combo]

        # Sobol dataset grouping plot
        bin_centers = 0.5 * (y_bins[:-1] + y_bins[1:])
        fig, ax = plt.subplots(nrows = len(np.unique(predictions_group_labels)), figsize = (10, 3*len(np.unique(predictions_group_labels))), sharey = True)
        for label in np.unique(predictions_group_labels):
            # Retrieve samples + spline predictions
            group_samples = predictions_samples[predictions_group_labels == label]
            # NOTE: only plotting a max number of samples for visualisation purposes... otherwise it would just overcrowd the graph and make it way to heavy!
            if group_samples.shape[0] > 200:
                group_samples = group_samples[np.random.choice(group_samples.shape[0], size = 200, replace = False)]
            # Plot each sample
            for i, sample in enumerate(group_samples):
                try:
                    ax[label].plot(sample, color = plots.palettes.blue_palette[i%8], alpha = 0.5)
                except:
                    ax.plot(sample, color = plots.palettes.blue_palette[i%8], alpha = 0.5)
            
            # Plot now the corresponding spline path
            spline = spline_representations[label]
            try:
                ax[label].plot(spline, color = 'red', linewidth = 1, label = 'Spline approx.')
            except:
                ax.plot(spline, color = 'red', linewidth = 1, label = 'Spline approx.')
            try: 
                ax[label].set_title(f'Group {label} - Class Combo {class_combo}')
                ax[label].legend()
                # NOTE: This way, we can more clearly see the different groups and their corresponding base paths across classes
                ax[label].set_ylim([synth_min - 0.1*(synth_max - synth_min), synth_max + 0.1*(synth_max - synth_min)])
                ax[label].set_ylabel('Value')
            except:
                ax.set_title(f'Group {label} - Class Combo {class_combo}')
                ax.legend()
                ax.set_ylim([synth_min - 0.1*(synth_max - synth_min), synth_max + 0.1*(synth_max - synth_min)])
                ax.set_ylabel('Value')
            fig.supxlabel('Time')
        plt.tight_layout()      

        fig.savefig(os.path.join(target_fig_path, f'synthetic_data_grouping_spline_representations_{class_combo}.png'), dpi = 100) 