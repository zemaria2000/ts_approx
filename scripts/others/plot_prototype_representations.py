import numpy as np
import pandas as pd
import os
import yaml
from decode_ts.utils import load_configs
from decode_ts.plotting import Plots
import matplotlib.pyplot as plt
import seaborn as sns
plots = Plots()
from decode_ts.utils import load_configs, load_ae_hyperparams, load_explanation_hyperparams, load_processed_data, encode_data, decode_data, base_bb_models
from munch import Munch
import joblib
from keras.models import load_model
import argparse

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--seed", type=int, required=True, help = "Seed for reproducibility")
    parser.add_argument("-d", "--dataset", help = "Whether to use a specific dataset or all", required = True, type = str)
    parser.add_argument("-m", "--model", help = "Whether to use a specific model or all", required = True, type = str)
    parser.add_argument("-r", "--representation", help = "Whether to use a specific representation or all", default = 'spline', type = str)

    return parser.parse_args()


if __name__ == '__main__':

    args = parse_args()
    configs = load_configs()
    # handle the arguments - need to ensure that these are comprised of the correct datasets and models. This is just a more manual script, so we shuoldn't need to handle the args in the same way as the other scripts
    target_ds = args.dataset
    target_model = args.model

    if args.representation not in ['spline', 'random', 'mean', 'median', 'medoid']:
        print(f"Representation {args.representation} is not valid. Defaulting to None")
        args.representation = None


    ####################################################################
    ################## LOAD ALL NECESSARY INFORMATION ################## 
    ####################################################################

    # black-box + ae models
    bb_model = joblib.load(os.path.join(configs.folders.models, target_ds.lower(), f"seed_{args.seed}", f"{target_model}.joblib"))
    ae_model = load_model(os.path.join(configs.folders.models, target_ds.lower(), f"seed_{args.seed}", 'autoencoder.keras'))
    decoder = ae_model.get_layer('decoder')

    # real data + sobol test set
    _, _, trainX, trainY, testX, testY = load_processed_data(ds_name = target_ds, seed = args.seed, processed_data_path = configs.folders.data)
    sobol_encodedX = np.load(os.path.join(configs.folders.data, target_ds.lower(), f"seed_{args.seed}", f'sobol_encoded_dataset.npy'))
    sobolX = decode_data(decoder, sobol_encodedX)

    # predictions, on real and sobol sets, for the decode approach
    real_decode_ts_preds = joblib.load(os.path.join(configs.folders.results, "decode_ts_predictions", target_ds.lower(), f"seed_{args.seed}", "real_info.joblib"))[target_model]
    sobol_decode_ts_preds = joblib.load(os.path.join(configs.folders.results, "decode_ts_predictions", target_ds.lower(), f"seed_{args.seed}", "sobol_info.joblib"))[target_model]
    ess_fit_preds = joblib.load(os.path.join(configs.folders.results, 'decode_ts_predictions', target_ds.lower(), f"seed_{args.seed}", f"ess_fit_info.joblib"))[target_model]

    # decode_ts explanation model
    decode_ts = joblib.load(os.path.join(configs.folders.models, target_ds.lower(), f"seed_{args.seed}", "decode_ts", f"decode_ts_model.joblib"))
    decode_ts_model = decode_ts[target_model]

    # representations, namely the spline hyperparameters
    real_representations = joblib.load(os.path.join(configs.folders.results, 'prototype_representations', target_ds.lower(), f"seed_{args.seed}", f"real_representations.joblib"))[target_model]
    sobol_representations = joblib.load(os.path.join(configs.folders.results, 'prototype_representations', target_ds.lower(), f"seed_{args.seed}", f"sobol_representations.joblib"))[target_model]


    ####################################################################
    ############### 1. AUTOENCODER RECONSTRUCTION QUALITY ##############
    ####################################################################        
    # NOTE: evaluating it on the real train data, and assessing 3 random indices
    
    reconstructions = ae_model.predict(trainX)
    random_indices = np.random.choice(trainX.shape[0], size = 3, replace = False)
    fig, axes = plt.subplots(ncols = 3, figsize = (15, 5))
    for i, idx in enumerate(random_indices):
        axes[i].plot(trainX[idx], label = 'Original', color = plots.palettes.custom_palette[0])
        axes[i].plot(reconstructions[idx], label = 'Reconstruction', color = plots.palettes.custom_palette[2])
        axes[i].set_title(f'Sample {idx} - Class {trainY[idx]}')
        axes[i].legend()
        axes[i].set_xlabel('Time Steps')
        axes[i].set_ylabel('Value')
    plt.tight_layout()        
    plt.show()



    ####################################################################
    ############# 2. PROTOTYPE GROUPING + SPLINES + MEDIAN #############
    ####################################################################   
    #   
    # Retrieve min and max values for the encoded synthetic dataset for plotting purposes
    synth_max, synth_min = np.max(sobolX), np.min(sobolX)

    for class_combo in decode_ts_model.keys():

        if class_combo not in sobol_decode_ts_preds.keys():
            continue
        
        # Retrieving the key information for the class - for synthetic and real dataset
        # Synth dataset
        y_bins = decode_ts_model[class_combo].y_bins
        sobol_combo_group_labels = sobol_decode_ts_preds[class_combo].group_labels
        sobol_original_group_labels = len(np.unique(ess_fit_preds[class_combo]['group_labels']))
        sobol_combo_samples_idx = sobol_decode_ts_preds[class_combo].sample_idxs
        sobol_combo_samples = sobolX[sobol_combo_samples_idx]
        base_paths = decode_ts_model[class_combo].base_paths

        if args.representation is not None:
            plot_representations = sobol_representations[class_combo][args.representation]

        # Sobol dataset grouping plot
        bin_centers = 0.5 * (y_bins[:-1] + y_bins[1:])
        fig, ax = plt.subplots(nrows = len(np.unique(sobol_combo_group_labels)), figsize = (10, 3*len(np.unique(sobol_combo_group_labels))), sharey = True)
        for label in np.unique(sobol_combo_group_labels):
            # Retrieve samples + spline predictions
            group_samples = sobol_combo_samples[sobol_combo_group_labels == label]
            # NOTE: only plotting a max number of samples for visualisation purposes... otherwise it would just overcrowd the graph and make it way to heavy!
            if group_samples.shape[0] > 200:
                group_samples = group_samples[np.random.choice(group_samples.shape[0], size = 200, replace = False)]
            # Plot each sample
            for i, sample in enumerate(group_samples):
                try:
                    ax[label].plot(sample, color = plots.palettes.blue_palette[i%8], alpha = 0.5)
                except:
                    ax.plot(sample, color = plots.palettes.blue_palette[i%8], alpha = 0.5)

            if args.representation is not None:
                # Plot now the corresponding representation path
                spline = plot_representations[label]
                try:
                    ax[label].plot(spline, color = 'red', linewidth = 1, label = args.representation)
                except:
                    ax.plot(spline, color = 'red', linewidth = 1, label = args.representation)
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

    print('stop')  