"""
    Script to test the clustering functionality of the ts_approx package
"""


import numpy as np
import os
import pandas as pd
from ts_approx.utils import load_configs
from ts_approx.knn_cluster import ClusterTimeSeries
from ts_approx.tree_approx import SplineSegment
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split



configs = load_configs()
SEED = 42
knn_kwargs = {
    'n_neighbors': 3,
    'weights': 'uniform',
    'metric': 'euclidean'
}


if __name__ == '__main__':

    # 1. LOAD THE DATA 
    train_df = pd.read_csv(os.path.join(configs.folders.data, 'CBF', 'CBF_TRAIN.tsv'), sep = '\t', header = None)
    test_df = pd.read_csv(os.path.join(configs.folders.data, 'CBF', 'CBF_TEST.tsv'), sep = '\t', header = None)
    data = np.concatenate((train_df.iloc[:, 1:].values, test_df.iloc[:, 1:].values), axis = 0)
    labels = np.concatenate((train_df.iloc[:, 0].values, test_df.iloc[:, 0].values), axis = 0)

    # 2. QUICK DATA PROCESSING
    le = LabelEncoder()
    labels = le.fit_transform(labels)
    X, testX, y, testY = train_test_split(data, labels, test_size = 0.15, random_state = SEED)

    # 3. TEST THE CLUSTERING
    cluster = ClusterTimeSeries(X, y)
    relevant_samples_idx, perf_df = cluster.identify_relevant_samples(n_splits = 5,
                                                                        knn_params = knn_kwargs)
    clusters = cluster.clusters_1(relevant_samples_idx = relevant_samples_idx)
    

