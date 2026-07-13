"""
    Script for plotting purposes. NOTE: for plotting purposes, I will only for now do the plots for the Rocket Classifier!!!!! However, this is easily adjustable
"""

import numpy as np
import pandas as pd
import os
import yaml
from ts_approx.utils import load_configs
from ts_approx.plotting import Plots
import matplotlib.pyplot as plt
import seaborn as sns
plots = Plots()
from ts_approx.utils import load_configs, load_ae_hyperparams, load_explanation_hyperparams, load_processed_data, encode_data, decode_data, base_bb_models
from munch import Munch
import joblib
from keras.models import load_model
import argparse
from ts_approx.nn import LatentBoundaryPenalty

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", help = "Whether to use a specific dataset or all", default = 'all')
    parser.add_argument("-m", "--model_name", help = "Name of the experiment where the optimised hyperparameters are stored", default = 'rocket')
    return parser.parse_args()

args = parse_args()
configs = load_configs()

bb_models = base_bb_models()
model_list = list(bb_models.keys())


# loading the datasets list
ds_list = [d for d in os.listdir(os.path.join(configs.folders.results, 'explanation_part'))]

# Initial configs
if args.dataset != 'all':
    if args.dataset in ds_list:
        ds_list = [args.dataset]
    else:
        raise ValueError(f"Dataset {args.dataset} not found in the list of datasets to use. Please check the name and try again.")

if args.model_name != 'rocket':
    if args.model_name == 'all':
        model_list = list(bb_models.keys())
    else:
        if args.model_name in model_list:
            model_list = [args.model_name]
        else:
            raise ValueError(f"Model {args.model_name} not found in the list of available models. Please check the name and try again.")
else:
    model_list = ['rocket']


if __name__ == '__main__':

    for ds_name in ds_list:

        for model_name in model_list:

            fig_path = os.path.join(configs.folders.figures, ds_name.lower(), model_name.lower())
            os.makedirs(fig_path, exist_ok = True)
        
            ###################################################################
            ############ 1. LOADING DIFFERENT RELEVANT INFORMATION ############
            ###################################################################

            # Hyperparams (relevant for plotting)
            ae_hyperparams, ae_batch_size = load_ae_hyperparams(configs = configs, ds_name = ds_name)
            explanation_hyperparams = load_explanation_hyperparams(configs = configs, ds_name = ds_name)
            # Pre-processed_data
            data, labels, _, _, _, _ = load_processed_data(ds_name = ds_name.lower(), processed_data_path = configs.folders.processed_data)
            real_min, real_max = np.max(data), np.min(data)
            # Synthetic data information
            overall_info = joblib.load(os.path.join(configs.folders.results, 'explanation_part', ds_name.lower(), 'overall_info.joblib'))[model_name]
            synthetic_data = np.load(os.path.join(configs.folders.results, 'explanation_part', ds_name.lower(), 'synthetic_dataset.npz'))
            synth_boundary = np.load(os.path.join(configs.folders.results, 'explanation_part', ds_name.lower(), 'synth_boundary_samples_info.npz'), allow_pickle = True)[model_name].item()
            synth_labels = np.load(os.path.join(configs.folders.results, 'explanation_part', ds_name.lower(), 'synth_labels.npz'), allow_pickle = True)[model_name]

            # Models
            knn_model_synth = joblib.load(os.path.join(configs.folders.models, ds_name.lower(), f'{model_name}_knn_synth.joblib'))
            knn_model_real = joblib.load(os.path.join(configs.folders.models, ds_name.lower(), f'{model_name}_knn_real.joblib'))
            autoencoder = load_model(os.path.join(configs.folders.models, ds_name.lower(), 'dr_model.keras'))
            history = np.load(os.path.join(configs.folders.results, 'explanation_part', ds_name.lower(), 'dr_history.npy'))

            # Spline information
            try:
                spline_info = joblib.load(os.path.join(configs.folders.results, 'spline_part', ds_name.lower(), 'spline_info.joblib'))[model_name]
            except:
                spline_info = None


            ###################################################################
            ################# 2. BUILD DIFFERENT TARGET PLOTS #################
            ###################################################################

            ### PLOTS FOR THE AUTOENCODER 

            # Plot 1 - DR model training history
            fig, ax = plt.subplots(figsize = (8, 6))
            ax.plot(history[0], label = 'Train Loss', color = plots.palettes.custom_palette[0])
            ax.plot(history[1], label = 'Val Loss', color = plots.palettes.custom_palette[2])
            ax.set_title('Training History')
            ax.set_xlabel('Epochs')
            ax.set_ylabel('Loss')
            ax.legend()
            fig.savefig(os.path.join(fig_path, f'ae_training_history.pdf'), dpi = 100)

            # Plot 2. Reconstruction quality for the DR model (choosing 3 random samples from the data set and plotting the original vs reconstructed time series)
            reconstructions = autoencoder.predict(data)
            random_indices = np.random.choice(data.shape[0], size = 3, replace = False)
            fig, axes = plt.subplots(ncols = 3, figsize = (15, 5))
            for i, idx in enumerate(random_indices):
                axes[i].plot(data[idx], label = 'Original', color = plots.palettes.custom_palette[0])
                axes[i].plot(reconstructions[idx], label = 'Reconstruction', color = plots.palettes.custom_palette[2])
                axes[i].set_title(f'Sample {idx} - Class {labels[idx]}')
                axes[i].legend()
                axes[i].set_xlabel('Time Steps')
                axes[i].set_ylabel('Value')
            plt.tight_layout()        
            fig.savefig(os.path.join(fig_path, f'ae_reconstruction_quality.pdf'), dpi = 100)


            ### SYNTHETIC DATASET PLOTS (ONLY IF WE HAVE A 2D LATENT SPACE AUTOENCODER)

            # Retrieve the encoded original and synthetic dataset
            encoded_real_data = encode_data(autoencoder.get_layer('encoder'), data)
            encoded_synth_data = synthetic_data['synth_encodedX']
            real_labels = labels

            # Comparing the original and synthetic datasets in 2D
            if ae_hyperparams.latent_dim == 2:
                fig, axes = plt.subplots(ncols = 2, figsize = (16, 5))
                # 1. Original samples in the encoded space
                sns.scatterplot(x = encoded_real_data[:, 0], y = encoded_real_data[:, 1], hue = real_labels, palette = plots.palettes.custom_palette, alpha = 0.6, ax = axes[0])
                axes[0].set_xlabel('Latent Dim. 1')
                axes[0].set_ylabel('Latent Dim. 2')
                axes[0].legend()
                axes[0].set_title('Original Training Samples in Encoded Space')
                # 2. Synthetic samples in the encoded space
                sns.scatterplot(x = encoded_synth_data[:, 0], y = encoded_synth_data[:, 1], hue = synth_labels, palette = plots.palettes.custom_palette, alpha = 0.6, ax = axes[1])
                axes[1].set_xlabel('Latent Dim. 1')
                axes[1].set_ylabel('Latent Dim. 2')
                axes[1].legend()
                axes[1].set_title('Synthetic Samples in Encoded Space')
                plt.tight_layout()
                fig.savefig(os.path.join(fig_path, f'synthetic_data_encoded_space.pdf'), dpi = 100)
        
            # Seeing the different class samples in the encoded space (once again, only if we have a 2D dataset)

            synth_boundary_samples_idx = synth_boundary['boundary_samples_idx']
            synth_remaining_samples_idx = synth_boundary['remaining_samples_idx']
            if ae_hyperparams.latent_dim == 2:
                fig, ax = plt.subplots(figsize = (10, 6))
                # Boundary samples
                sns.scatterplot(x = encoded_synth_data[synth_boundary_samples_idx, 0], y = encoded_synth_data[synth_boundary_samples_idx, 1], hue = synth_labels[synth_boundary_samples_idx], 
                                # label = 'Synthetic Samples', 
                                marker = 'o', 
                                s = 50, 
                                palette = [plots.palettes.custom_palette[i] for i in np.unique(labels)],
                                ax = ax)
                # All other samples
                sns.scatterplot(x = encoded_synth_data[synth_remaining_samples_idx, 0], y = encoded_synth_data[synth_remaining_samples_idx, 1], hue = synth_labels[synth_remaining_samples_idx], 
                                # label = 'Synthetic Samples', 
                                marker = 'o', 
                                s = 10, 
                                palette = [plots.palettes.custom_palette[i] for i in np.unique(labels)], 
                                alpha = 0.5,
                                ax = ax)
                ax.set_xlabel('Latent Dim 1')
                ax.set_ylabel('Latent Dim 2')
                fig.savefig(os.path.join(fig_path, f'synthetic_data_boundary_samples.pdf'), dpi = 300)            


            ### SYNTHETIC DATASET GROUPING - plotting the final result from grouping the synthetic dataset per class

            # Retrieve min and max values for the encoded synthetic dataset for plotting purposes
            synth_max, synth_min = np.max(synthetic_data['synthX']), np.min(synthetic_data['synthX'])

            for class_combo in overall_info.keys():
                
                # Retrieving the key information for the class - for synthetic and real dataset
                # Synth dataset
                y_bins = overall_info[class_combo].base_info.y_bins
                synth_combo_group_labels = overall_info[class_combo].group_labels
                synth_combo_samples_idx = overall_info[class_combo].sample_idxs
                synth_combo_samples = synthetic_data['synthX'][synth_combo_samples_idx]
                base_paths = overall_info[class_combo].base_info.base_paths
                # Real dataset
                try:
                    real_combo_samples_idx = overall_info[class_combo].real_data_info.sample_idxs
                    real_combo_samples = data[real_combo_samples_idx]
                    real_combo_group_labels = overall_info[class_combo].real_data_info.sample_groups
                except:
                    real_combo_samples_idx = None
                    real_combo_samples = None
                    real_combo_group_labels = None

                # Synthetic dataset grouping plot
                bin_centers = 0.5 * (overall_info[class_combo].base_info.y_bins[:-1] + overall_info[class_combo].base_info.y_bins[1:])
                fig, ax = plt.subplots(nrows = len(np.unique(synth_combo_group_labels)), figsize = (10, 3*len(np.unique(synth_combo_group_labels))), sharey = True)
                for label in np.unique(synth_combo_group_labels):
                    # Retrieve samples + spline predictions
                    group_samples = synth_combo_samples[synth_combo_group_labels == label]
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
                    if spline_info is not None:
                        spline = spline_info[class_combo][label].spline_segment
                        preds = spline.predict()
                        try:
                            ax[label].plot(preds, color = 'red', linewidth = 1, label = 'Spline approx.')
                        except:
                            ax.plot(preds, color = 'red', linewidth = 1, label = 'Spline approx.')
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
                fig.savefig(os.path.join(fig_path, f'synthetic_data_grouping_class_combo_{class_combo}.pdf'), dpi = 300)    


                # Real dataset grouping plot
                if real_combo_samples is not None:
                    fig, ax = plt.subplots(nrows = len(np.unique(overall_info[class_combo].group_labels)), figsize = (10, 3*len(np.unique(overall_info[class_combo].group_labels))), sharey = True)
                    for label in np.unique(overall_info[class_combo].group_labels):
                        # Retrieve samples + spline predictions
                        group_samples = real_combo_samples[real_combo_group_labels == label]
                        # Plot each sample
                        for i, sample in enumerate(group_samples):
                            try:
                                ax[label].plot(sample, color = plots.palettes.blue_palette[i%8], alpha = 0.5)
                                ax[label].set_ylabel('Value')
                            except:
                                ax.plot(sample, color = plots.palettes.blue_palette[i%8], alpha = 0.5)
                                ax.set_ylabel('Value')

                        # Plot now the corresponding spline path
                        if spline_info is not None:
                            spline = spline_info[class_combo][label].spline_segment
                            preds = spline.predict()
                            try:
                                ax[label].plot(preds, color = 'red', linewidth = 1, label = 'Spline approx.')
                            except:
                                ax.plot(preds, color = 'red', linewidth = 1, label = 'Spline approx.')
                            try: 
                                ax[label].set_title(f'Group {label} - Class Combo {class_combo}')
                                ax[label].legend()
                                # NOTE: This way, we can more clearly see the different groups and their corresponding base paths across classes
                                ax[label].set_ylim([synth_min - 0.1*(synth_max - synth_min), synth_max + 0.1*(synth_max - synth_min)])
                            except:
                                ax.set_title(f'Group {label} - Class Combo {class_combo}')
                                ax.legend()
                                ax.set_ylim([synth_min - 0.1*(synth_max - synth_min), synth_max + 0.1*(synth_max - synth_min)])
                    fig.supxlabel('Time')
                    plt.tight_layout()
                    fig.savefig(os.path.join(fig_path, f'real_data_grouping_class_combo_{class_combo}.pdf'), dpi = 300)