"""
    Preprocessing pipeline for all the data
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from ts_approx.utils import load_configs
import os
import joblib

def z_normalize_per_series(X, eps=1e-8):
    """
    Z-normalize each time series independently.
    X shape: (n_samples, series_length)
    """
    mean = X.mean(axis = 1, keepdims = True)
    std = X.std(axis = 1, keepdims = True)
    return (X - mean) / (std + eps)

def preprocess(data: np.ndarray, labels: np.ndarray,
               ds_name: str,
               test_size: float = 0.2,
               store_info: bool = True):
    """
        Function that will pre-process, the same way, all the datasets from the repository that are going to be used in the experiments
    """

    configs = load_configs()

    # 1. Replace NaNs
    data = np.nan_to_num(data, nan = 0.0, posinf = 0.0, neginf = 0.0)

    # 2. Label encoder for labels
    le = LabelEncoder()
    labels = le.fit_transform(labels)

    # 3. Normalisation sample-by-sample
    data = z_normalize_per_series(data)

    # 3. Train-test split
    trainX, testX, trainY, testY = train_test_split(data, labels, test_size = test_size, random_state = int(configs.general_configs.seed), stratify = labels, shuffle = True)

    # 5. Storing all info if needed
    if store_info:
        # directory
        store_path = os.path.join(configs.folders.processed_data, ds_name.lower())
        os.makedirs(store_path, exist_ok = True)
        # store info
        np.savez_compressed(os.path.join(store_path, f'{ds_name.lower()}_data.npz'),
                              data = data,
                              labels = labels,
                              trainX = trainX,
                              trainY = trainY,
                              testX = testX,
                              testY = testY)
        return
    
    return trainX, trainY, testX, testY
        



