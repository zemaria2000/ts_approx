"""
    Preprocessing pipeline for all the data
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from decode_ts.utils import load_configs
import os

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
               seed: int,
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

    # 3. Train-test split on indexes to spare storage space
    indices = np.arange(data.shape[0])
    train_idx, test_idx = train_test_split(indices,
                                           test_size = test_size,
                                           random_state = seed,
                                           stratify = labels,
                                           shuffle = True)

    # 5. Storing all info if needed
    if store_info:
        # directory
        store_path = os.path.join(configs.folders.data, ds_name.lower(), f'seed_{seed}')
        os.makedirs(store_path, exist_ok = True)
        # store info
        np.savez_compressed(os.path.join(store_path, f'{ds_name.lower()}_data.npz'),
                              data = data,
                              labels = labels,
                              train_idx = train_idx,
                              test_idx = test_idx)
        return

    return data, labels, data[train_idx], labels[train_idx], data[test_idx], labels[test_idx]
        



