"""
    Script focused on analysing class and group distributions for all tested models across all tested datasets
"""

import numpy as np
import pandas as pd
import os
from ts_approx.utils import load_configs, load_processed_data, make_serializable
import tqdm
import joblib
from munch import Munch
import json

configs = load_configs()

if __name__ == '__main__':

    # Dataset list
    # NOTE: instead of loading it, we will only do it to the datasets that are available in the results folder
    ds_list = [d for d in os.listdir(os.path.join(configs.folders.results, 'explanation_part'))]

    df = pd.DataFrame()
    results_path = configs.folders.results
    target_results_path = os.path.join(results_path, 'clf_comparison', 'class_analysis')
    os.makedirs(target_results_path, exist_ok = True)

    store_dict = Munch()

    for ds_name in tqdm.tqdm(ds_list):

        tqdm.tqdm.write(f'Processing dataset: {ds_name}')

        store_dict[ds_name.lower()] = Munch()

        # Load the necessary information
        # 1. Original data
        data, labels, _, _, _, _ = load_processed_data(ds_name = ds_name.lower(), processed_data_path = configs.folders.processed_data)
        # 2. Synthetic data
        synthetic_data = np.load(os.path.join(results_path, 'explanation_part', ds_name.lower(), 'synthetic_dataset.npz'))
        synthX = synthetic_data['synthX']
        # 3. Group information
        overall_info = joblib.load(os.path.join(results_path, 'explanation_part', ds_name.lower(), 'overall_info.joblib'))
        # 4. Boundary sample information    
        synth_boundary_info = np.load(os.path.join(results_path, 'explanation_part', ds_name.lower(), 'synth_boundary_samples_info.npz'), allow_pickle = True)     
        # 5. Labels 
        synth_labels = np.load(os.path.join(results_path, 'explanation_part', ds_name.lower(), 'synth_labels.npz'), allow_pickle = True)                

        # Compute the class distribution for the real dataset
        real_class_dist = np.bincount(labels, minlength = len(np.unique(labels)))
        real_class_dist_perc = real_class_dist/len(labels)
        store_dict[ds_name.lower()].real_class_dist = real_class_dist
        store_dict[ds_name.lower()].real_class_dist_perc = real_class_dist_perc
        store_dict[ds_name.lower()].overall_info = Munch()

        # Start now the analysis of the synthetic dataset
        # NOTE: For each model, the synthetic dataset is the same in terms of X points, but the labels are given based on the model predictions. That is the main core difference

        for model_name in overall_info.keys():

            store_dict[ds_name.lower()].overall_info[model_name] = Munch()

            # Extract the synthetic labels for this specific model + boundary sample info
            model_synth_labels = synth_labels[model_name]
            model_synth_boundary_info = synth_boundary_info[model_name].item()

            # Compute the class distribution for the synthetic dataset
            synth_class_dist = np.bincount(model_synth_labels, minlength = len(np.unique(labels)))
            synth_class_dist_perc = synth_class_dist/len(model_synth_labels)
            # Number of boundary samples
            n_boundary_samples = len(model_synth_boundary_info['boundary_samples_idx'])
            # Store this information
            store_dict[ds_name.lower()].overall_info[model_name].synth_class_dist = synth_class_dist
            store_dict[ds_name.lower()].overall_info[model_name].synth_class_dist_perc = synth_class_dist_perc
            store_dict[ds_name.lower()].overall_info[model_name].n_boundary_samples = n_boundary_samples

            store_dict[ds_name.lower()].overall_info[model_name]['synth_info'] = Munch()
            store_dict[ds_name.lower()].overall_info[model_name]['real_info'] = Munch()

            # Analysing now the specific group insights - synthetic data
            for group in overall_info[model_name].keys():
                # Synthetic data group information
                n_samples = len(overall_info[model_name][group].sample_idxs)
                n_groups = len(np.unique(overall_info[model_name][group].group_labels))
                group_dist = np.bincount(overall_info[model_name][group].group_labels, minlength = n_groups)
                group_dist_perc = group_dist/n_samples
                
                store_dict[ds_name.lower()].overall_info[model_name]['synth_info'][group] = Munch()
                store_dict[ds_name.lower()].overall_info[model_name]['synth_info'][group].n_samples = n_samples
                store_dict[ds_name.lower()].overall_info[model_name]['synth_info'][group].n_groups = n_groups
                store_dict[ds_name.lower()].overall_info[model_name]['synth_info'][group].group_dist = group_dist
                store_dict[ds_name.lower()].overall_info[model_name]['synth_info'][group].group_dist_perc = group_dist_perc

                # Real data group information
                if hasattr(overall_info[model_name][group], 'real_data_info'):
                    n_real_samples = len(overall_info[model_name][group].real_data_info.sample_idxs)
                    n_groups = len(np.unique(overall_info[model_name][group].real_data_info.sample_groups))
                    group_dist = np.bincount(overall_info[model_name][group].real_data_info.sample_groups, minlength = n_groups)
                    group_dist_perc = group_dist/n_real_samples

                    store_dict[ds_name.lower()].overall_info[model_name]['real_info'][group] = Munch()
                    store_dict[ds_name.lower()].overall_info[model_name]['real_info'][group].n_samples = n_real_samples
                    store_dict[ds_name.lower()].overall_info[model_name]['real_info'][group].n_groups = n_groups
                    store_dict[ds_name.lower()].overall_info[model_name]['real_info'][group].group_dist = group_dist
                    store_dict[ds_name.lower()].overall_info[model_name]['real_info'][group].group_dist_perc = group_dist_perc

    store_dict = make_serializable(store_dict)

    # Save the store_dict as a json file
    with open(os.path.join(target_results_path, 'class_analysis_results.json'), 'w') as f:
        json.dump(store_dict, f, indent = 4)