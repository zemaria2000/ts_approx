"""
    Script to test the clustering functionality of the ts_approx package
"""


import numpy as np
import os
import pandas as pd
import tqdm
from ts_approx.utils import load_configs
from ts_approx.knn_cluster import ClusterTimeSeries
from ts_approx.cluster import ClusterTimeSeriesClassifier
from ts_approx.tree_approx import SplineSegment
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import matthews_corrcoef as MCC
from scipy.spatial.distance import euclidean
import matplotlib.pyplot as plt
import seaborn as sns
palette = sns.color_palette('Paired', n_colors = 16)


configs = load_configs()
SEED = 42

knn_kwargs = {
    'n_neighbors': 3,
    'weights': 'uniform',
    'metric': 'euclidean'
}

linear_seg_configs = {
    'max_depth': 8,
    'min_segment_len': 10,
    'criterium': 'rdp',
    'min_diff': 0.001
}

spline_configs = {
    'max_degree': 4,
    'perf_criterium': 'mse',
    'comp_criterium': 'ln',
    'comp_penalty_term': 0.05
}


if __name__ == '__main__':

    # 1. LOAD THE DATA 
    train_df = pd.read_csv(os.path.join(configs.folders.data, 'ECG200', 'ECG200_TRAIN.tsv'), sep = '\t', header = None)
    test_df = pd.read_csv(os.path.join(configs.folders.data, 'ECG200', 'ECG200_TEST.tsv'), sep = '\t', header = None)
    data = np.concatenate((train_df.iloc[:, 1:].values, test_df.iloc[:, 1:].values), axis = 0)
    labels = np.concatenate((train_df.iloc[:, 0].values, test_df.iloc[:, 0].values), axis = 0)

    # 2. QUICK DATA PROCESSING
    le = LabelEncoder()
    labels = le.fit_transform(labels)
    X, testX, y, testY = train_test_split(data, labels, test_size = 0.15, random_state = SEED, stratify = labels)

    # 3. TEST THE CLUSTERING
    cluster = ClusterTimeSeriesClassifier(X, y)
    # Create our clusters
    cluster.create_clusters(#n_clusters = [5, 5, 7],
                            n_clusters = 5,
                            min_samples_per_cluster = 2,
                            random_state = SEED)
    # Create now our classifier 
    cluster_clf = cluster.Classifier(cluster)
    cluster_clf.fit_classifier(linear_seg_configs = linear_seg_configs, 
                               spline_configs = spline_configs)
    spline_preds = cluster_clf.spline_predict()
    # Plotting our spline segment preds!!
    for i, (spline, preds) in enumerate(zip(cluster_clf.splines, spline_preds)):
        label = cluster_clf.cluster_labels[i]
        fig, ax = spline.plots.plot_predictions(x = spline.t,
                                                    y_pred = preds,
                                                    y_true = spline.y,
                                                    split_points = spline.SPLIT_IDX,
                                                    orig_color = palette[2*label + 1],
                                                    pred_color = 'black',
                                                )
    y_pred, distances = cluster_clf.predict(spline_preds, 
                                            testX,
                                            metric = 'sqeuclidean', 
                                            return_distances = True)
    
    # Evaluate the performance of the classifier
    mcc_score = MCC(testY, y_pred)
    print(f'Matthews Correlation Coefficient: {mcc_score:.4f}')
