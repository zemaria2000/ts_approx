"""
    Script to test the optimised KMeans Clustering models, and compare them against standard Time Series Classification models
"""

import numpy as np
import pandas as pd
import os
from ts_approx.utils import load_configs
from ts_approx.cluster import ClusterTimeSeriesClassifier
import yaml
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import tqdm
# A series of classifiers
from sktime.classification.distance_based import KNeighborsTimeSeriesClassifier, ProximityForest
from sktime.classification.kernel_based import TimeSeriesSVC
from sktime.classification.hybrid import HIVECOTEV2
from sktime.classification.deep_learning import CNNClassifier, MLPClassifier
# Metrics
from sklearn.metrics import matthews_corrcoef as MCC

def load_opt_params(ds_name: str, opt_path: str):
    """
        Function that will retrieve the optimised parameters for a given dataset and optimised model.
    """
    path = os.path.join(opt_path, ds_name)
    with open(os.path.join(path, 'hyperparams.yaml'), 'r') as f:
        opt_params = yaml.safe_load(f)
    
    # Splitting them into three groups of params
    cluster_hyperparams = opt_params['cluster_hyperparams']
    linear_seg_hyperparams = opt_params['linear_seg_hyperparams']
    spline_hyperparams = opt_params['spline_hyperparams']

    return cluster_hyperparams, linear_seg_hyperparams, spline_hyperparams


def pre_process_data(X, y, test_size = 0.15, random_state = 42):
    le = LabelEncoder()
    y = le.fit_transform(y)
    trainX, testX, trainY, testY = train_test_split(X, y, test_size = test_size, random_state = random_state, stratify = y)
    return trainX, testX, trainY, testY


# Some default stuff
CONFIGS = load_configs()

MODELS = {
    'knn': KNeighborsTimeSeriesClassifier(n_neighbors = 5,
                                          weights = 'uniform',
                                          distance = 'dtw'),
    'prox_forest': ProximityForest(random_state = 42,
                                   n_estimators = 50,
                                   max_depth = 10),
    'ts_svc': TimeSeriesSVC(class_weight = 'balanced',
                            random_state = 42),
    'hivecotev2': HIVECOTEV2(random_state = 42,
                             time_limit_in_minutes = 2),
    'cnn': CNNClassifier(random_state = 42,
                         n_epochs = 50,
                         batch_size = 16),
    'mlp': MLPClassifier(random_state = 42,
                         n_epochs = 50,
                         batch_size = 16)
}

DS_LIST = ['CBF', 'ECG200', 'ECG5000', 'FaceFour', 'GunPoint', 'ItalyPowerDemand', 'SonyAIBORobotSurface1', 'SyntheticControl']


if __name__ == '__main__':

    metrics_df = pd.DataFrame()

    for ds_name in tqdm.tqdm(DS_LIST):

        # 1. LOAD THE DATA
        train_df = pd.read_csv(os.path.join(CONFIGS.folders.data, ds_name, f'{ds_name}_TRAIN.tsv'), sep = '\t', header = None)
        test_df = pd.read_csv(os.path.join(CONFIGS.folders.data, ds_name, f'{ds_name}_TEST.tsv'), sep = '\t', header = None)
        data = np.concatenate((train_df.iloc[:, 1:].values, test_df.iloc[:, 1:].values), axis = 0)
        labels = np.concatenate((train_df.iloc[:, 0].values, test_df.iloc[:, 0].values), axis = 0)

        # 2. PRE-PROCESS THE DATA
        trainX, testX, trainY, testY = pre_process_data(data, labels)

        # 3. LOAD THE OPTIMISED HYPERPARAMETERS
        cluster_hyperparams, linear_seg_hyperparams, spline_hyperparams = load_opt_params(ds_name = ds_name, opt_path = CONFIGS.folders.optimisations)

        # 4. TEST THE CLUSTERING MODEL
        cluster_model = ClusterTimeSeriesClassifier(trainX, trainY)
        cluster_model.create_clusters(**cluster_hyperparams)
        cluster_clf = cluster_model.Classifier(cluster_model)
        cluster_clf.fit_classifier(linear_seg_configs = linear_seg_hyperparams,
                                   spline_configs = spline_hyperparams)
        spline_preds = cluster_clf.spline_predict()
        y_pred = cluster_clf.predict(spline_preds = spline_preds,
                                     X = testX,
                                     metric = 'euclidean',
                                     return_distances = False)
        cluster_metrics = MCC(testY, y_pred)
        metrics_df = pd.concat([metrics_df, pd.DataFrame({'dataset': ds_name, 'model': 'cluster_clf', 'MCC': cluster_metrics}, index = [0])], ignore_index = True)

        # 5. TEST THE OTHER MODELS
        for model_name, model in tqdm.tqdm(MODELS.items(), desc = 'Testing other models', leave = False):
            model.fit(trainX, trainY)
            y_pred = model.predict(testX)
            model_metrics = MCC(testY, y_pred)
            metrics_df = pd.concat([metrics_df, pd.DataFrame({'dataset': ds_name, 'model': model_name, 'MCC': model_metrics}, index = [0])], ignore_index = True)

    # 6. SAVE THE METRICS
    metrics_df.to_csv(os.path.join(CONFIGS.folders.results, 'cluster_clf_comparison_metrics.csv'), index = False)