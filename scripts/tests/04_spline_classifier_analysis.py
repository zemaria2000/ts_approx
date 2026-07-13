"""
    Comparative analysis where I will compare several types of results:
    1. Effective group attribution based on the true labels - for each real sample, attribute it to a group based on the comparison between either the (1) spline or the (2) top path... I need to run both and then analyse the results.
    2. For each spline in each group, do the following: calculate (1) the distance from that spline to all real samples from that class, and (2) the distance from that spline to all real samples from other classes. We would expect that for good classifiers, the distance 1 should be smaller than distance 2
    3. Use 1 as a classifier and assess the different classification metrics. It would be expected that the better the black-box classifier, the better the spline classifier as well
"""

import os
import numpy as np
import pandas as pd
from ts_approx.utils import load_configs, load_processed_data
from ts_approx.explanation_module import *
import joblib
import tqdm
from sklearn.metrics import matthews_corrcoef as mcc
from sklearn.metrics import precision_recall_fscore_support
from imblearn.under_sampling import RandomUnderSampler

configs = load_configs()

# Dataset list to analyse
ds_list = [d for d in os.listdir(os.path.join(configs.folders.results, 'spline_part'))]

results_path = os.path.join(configs.folders.results, 'spline_classifier')
os.makedirs(results_path, exist_ok = True)

def _compute_distance(path1, 
                      path2, 
                      metric: str = 'hamming', 
                      ):
    """
        Auxiliary function that computes distances between two paths (it is used in grid format)
        Args:
            - path1 (np.ndarray): the path for the first sample, of shape (n_timesteps, )
            - path2 (np.ndarray): the path for the second sample, of shape (n_timesteps, )
            - metric (str): the distance metric to use. It currently supports ['euclidean', 'manhattan', 'hamming']. With hamming being focused on the grid-like distances
    """
    if metric == 'hamming':
        return hamming(path1, path2)
    elif metric == 'euclidean':
        return euclidean(path1, path2)
    elif metric == 'manhattan':
        return minkowski(path1, path2, p = 1)
    else:
        raise ValueError(f"Unsupported metric: {metric}")

def retrieve_metrics(real_labels, pred_labels):
    """
        Auxiliary function to retrieve some target metrics for the classification task.
    """

    # 1. Overall metrics
    precision, recall, f1_score, support = precision_recall_fscore_support(real_labels, pred_labels, average = 'weighted')
    mcc_score = mcc(real_labels, pred_labels)

    # 2. Per class counts
    unique_labels = np.unique(real_labels)
    per_class_counts = dict()
    for label in unique_labels:
        real_label_idx = np.where(real_labels == label)[0]
        pred_label_counts = np.bincount(pred_labels[real_label_idx], minlength = len(unique_labels))
        per_class_counts[label] = pred_label_counts
    
    # Create a dataframe to store everything
    metrics_df = pd.DataFrame({
        'precision': [precision],
        'recall': [recall],
        'f1_score': [f1_score],
        'support': [support],
        'mcc_score': [mcc_score]
    })

    return metrics_df


if __name__ == '__main__':

    overall_df = pd.DataFrame()
    overall_df_spline = pd.DataFrame()

    for ds_name in tqdm.tqdm(ds_list):
    # for ds_name in ['arrowhead']:

        if ds_name.lower() in ['meat', 'shapeletsim', 'trace', 'wine']:
            continue

        ###################################################################
        ######################### 0. DATA LOADING #########################
        ###################################################################        

        # Load the real data
        real_data, real_labels, _, _, _, _ = load_processed_data(ds_name = ds_name.lower(), processed_data_path = configs.folders.processed_data)

        # Create a balanced subset for the real data to have balanced metrics
        rus = RandomUnderSampler(random_state = configs.general_configs.seed)
        real_data, real_labels = rus.fit_resample(real_data, real_labels)

        # Extract the information dictionaries
        overall_info = joblib.load(os.path.join(configs.folders.results, 'explanation_part', ds_name.lower(), 'overall_info.joblib'))
        spline_info = joblib.load(os.path.join(configs.folders.results, 'spline_part', ds_name.lower(), 'spline_info.joblib'))

        # # Creating wieghts for the different groups based on the number of samples in each group
        # group_weights = dict()
        # for group_combo in overall_info.keys():
        #     if len(group_combo) > 4:   # NOTE: we only want to analyse the groups for single classes
        #         continue
        #     class_label = int(group_combo[1])
        #     counts = np.unique(overall_info[group_combo].group_labels, return_counts = True)[1]
        #     group_weights_aux = counts/np.sum(counts)
        #     group_weights[class_label] = group_weights_aux

        for model_name in tqdm.tqdm(spline_info.keys(), desc = 'Model'):

            ####################################################################
            ########################### 2. SPLINE CLF ##########################
            ####################################################################

            # NOTE: now, I will create s "spline classifier". This clf will assign each real sample to the group of the closest spline. Then, I will compare the provided labels with the real labels and compute the classification metrics. The idea is that if the black-box model is good, then the spline classifier should also be good.

            # Choose the spline info dict relative to a specific bb model
            spline_info_aux = spline_info[model_name]

            # 2.1. Retrieve all splines
            spline_preds = None
            labels_per_spline = []
            # NOTE: group labels have already been previously created!

            for group_combo in spline_info_aux.keys():
                if len(group_combo) > 4:   # NOTE: we only want to analyse the groups for single classes
                    continue
                label = int(group_combo[1])

                for i in spline_info_aux[group_combo].keys():
                    spline = spline_info_aux[group_combo][i]['spline_segment']
                    if spline_preds is None:
                        spline_preds = spline.predict()
                        spline_preds = spline_preds[None, :]
                    else:
                        spline_preds_aux = spline.predict()
                        spline_preds_aux = spline_preds_aux[None, :]
                        spline_preds = np.concatenate((spline_preds, spline_preds_aux), axis = 0)
                    labels_per_spline.append(label)

            labels_per_spline = np.array(labels_per_spline)
            
            # 2.2. For each real sample, find the closest spline 
            
            # 2.2.1. Compute distances to all splines
            spline_dists = np.zeros((len(real_data), len(spline_preds)))
            for i, sample in enumerate(real_data):
                spline_dists[i] = np.array([_compute_distance(sample, spline_pred, metric = 'euclidean') for spline_pred in spline_preds])
            
            # 2.2.2. For each spline, extract its label 
            aux_label = np.argmin(spline_dists, axis = 1)
            spline_labels = labels_per_spline[aux_label]

            # 2.2.3. Compute the classification metrics for the spline classifier
            metrics_df_spline = retrieve_metrics(real_labels, spline_labels)

            
            # 3. Store the results
            metrics_df_spline['dataset'] = ds_name
            metrics_df_spline['model'] = model_name
            overall_df_spline = pd.concat((overall_df_spline, metrics_df_spline), ignore_index = True)

            # Store the overall results
            overall_df_spline.to_csv(os.path.join(results_path, 'spline_classifier_metrics.csv'), index = False)
