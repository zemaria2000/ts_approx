"""
    First test, to see the performance of a black-box classifier (RocketClassifier) on all datasets to see good performing and bad performing datasets. Note that this is a very simple test, and may not be representative of the actual performance of the model - we are not tuning its hyperparameters...
"""

import numpy as np
import pandas as pd
from ts_approx.utils import load_configs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import matthews_corrcoef as MCC
import tqdm
import os
from sktime.classification.kernel_based import RocketClassifier
from copy import deepcopy

def z_normalize_per_series(X, eps=1e-8):
    """
    Z-normalize each time series independently.
    X shape: (n_samples, series_length)
    """
    mean = X.mean(axis = 1, keepdims = True)
    std = X.std(axis = 1, keepdims = True)
    return (X - mean) / (std + eps)

# Configs
configs = load_configs()
results_path = os.path.join(configs.folders.results, '00_methodology_tests', 'baseline_performance')
os.makedirs(results_path, exist_ok = True)

# base model
base_model = RocketClassifier(rocket_transform = 'minirocket', 
                              random_state = configs.general_configs.seed)

if __name__ == '__main__':

    data_path = configs.folders.data
    ds_list = os.listdir(data_path)

    # Loop through datasets
    dataset_results = pd.DataFrame()

    for ds in tqdm.tqdm(ds_list):

        # Load dataset
        train_df = pd.read_csv(os.path.join(data_path, ds, f'{ds}_TRAIN.tsv'), sep = '\t', header = None)
        test_df = pd.read_csv(os.path.join(data_path, ds, f'{ds}_TEST.tsv'), sep = '\t', header = None)
        data = np.concatenate((train_df.iloc[:, 1:].values, test_df.iloc[:, 1:].values), axis = 0)
        labels = np.concatenate((train_df.iloc[:, 0].values, test_df.iloc[:, 0].values), axis = 0)

        # Some base pre-processing
        # Replace NaNs
        data = np.nan_to_num(data, nan = 0.0, posinf = 0.0, neginf = 0.0)
        # Label encoder
        le = LabelEncoder()
        labels = le.fit_transform(labels)
        # # Normalisation smaple-by-sample
        # data = z_normalize_per_series(data)
        # Train-test-split
        trainX, testX, trainY, testY = train_test_split(data, labels, test_size = 0.2, random_state = int(configs.general_configs.seed), stratify = labels, shuffle = True)

        # Fit the black-box model + evaluate
        model = deepcopy(base_model)
        model.fit(trainX, trainY)
        preds = model.predict(testX)
        mcc_score = MCC(testY, preds)
        dataset_results = pd.concat([dataset_results, pd.DataFrame({'dataset': [ds], 'mcc': [mcc_score]})], ignore_index = True)
        dataset_results = dataset_results.reset_index(drop = True)

        # Save results
        dataset_results.to_csv(os.path.join(results_path, 'baseline_performance.csv'), index = False)

        tqdm.tqdm.write(f'Dataset: {ds} - MCC: {mcc_score}')

