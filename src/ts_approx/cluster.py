import numpy as np
import pandas as pd
import os
import tqdm
from copy import deepcopy
from scipy.spatial import distance
from tslearn.clustering import TimeSeriesKMeans as TSKmeans
from .plotting import Plots
from .utils import load_configs
from .tree_approx import SplineSegment
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Union

class ClusterTimeSeriesClassifier:

    def __init__(self, X, y):
        """
            Instantiating the class, we will need the data and the labels to perform the clustering
            Args:
                - X (np.array): np.array of shape (n_samples, n_time_steps) containing the time series data
                - y (np.array): np.array of shape (n_samples,) containing the labels for each time series
        """
        self.X = X
        self.y = y 
        self.plots = Plots()
        self.configs = load_configs()

    
    def elbow_method(self,
                     max_cluster_size: int = 10,
                     save_figs = False,
                     **kmeans_kwargs):
        """
            Implementing the elbow method to find the optimal number of clusters for our data. The intertia metric will be used in the plots.
            Args:
                - max_cluster_size (int) the maximum number of clusters to test for
        """

        # Auxiliary step to define the color palette
        color_palette = np.array(self.plots.palettes.custom_palette)[np.unique(self.y) % len(self.plots.palettes.custom_palette)]

        for i, label in enumerate(np.unique(self.y)):
            class_samples = self.X[self.y == label]
            inertia = []
            n_clusters = np.arange(2, max_cluster_size + 1, 1)
            for cluster_size in (n_clusters):
                kmeans = TSKmeans(n_clusters=cluster_size, **kmeans_kwargs)
                kmeans.fit(class_samples)   
                inertia.append(kmeans.inertia_)
            # Plotting the intertia values for the different cluster sizes
            fig, ax = plt.subplots(figsize = (6, 4))
            ax.plot(n_clusters, inertia, marker = 'o', color = color_palette[i])
            ax.set_title(f'Inertia values for different cluster sizes for class {label}')
            ax.set_xlabel('Number of clusters')
            ax.set_ylabel('Inertia')
            
            if save_figs:
                fig_path = os.path.join(self.configs.folders.figures, 'clusters')
                os.makedirs(fig_path, exist_ok = True)
                fig.savefig(os.path.join(fig_path, f'{label}_elbow_method.png'))

            plt.show()


    def create_clusters(self,
                        n_clusters: Union[int, list] = 5,
                        min_samples_per_cluster: int = 2,
                        **kmeans_kwargs
                        ):
        """
            Function to create the clusters for our data, given a number of clusters to create. The function will return the cluster labels for each sample and the cluster centers.
            Args:
                - n_clusters (int or list): the number of clusters to create for each class. If an int is provided, the same number of clusters will be created for each class. If a list is provided, it should have the same length as the number of classes and will specify the number of clusters to create for each class.
                - min_samples_per_cluster (int): the minimum number of samples that should be in each cluster. If a cluster has less than this number of samples, it will be merged with the closest cluster.
        """

        # In case we have an int, we will create a list with the same number of clusters for each class
        if isinstance(n_clusters, int):
            n_clusters = [n_clusters] * len(np.unique(self.y))
        self.cluster_info = dict()

        for i, label in enumerate(np.unique(self.y)):
            # Instantiate a set of new local cluster variables
            cluster_idxs, cluster_labels = [], []

            # Retrieve indices and the samples
            sample_indices = np.where(self.y == label)[0]
            class_samples = np.expand_dims(self.X[sample_indices], axis = -1)
            # Fit our KMeans model
            kmeans = TSKmeans(n_clusters=n_clusters[i], **kmeans_kwargs)
            kmeans.fit(class_samples)
            # Conduct the predictions
            cluster_preds = kmeans.predict(class_samples)

            # Store relevant info
            for clust in np.unique(cluster_preds):
                cluster_idxs.append(sample_indices[cluster_preds == clust])
                cluster_labels.append(label)

            # Conduct now our verification step to check if we have any cluster with less than the minimum number of samples. If so, we will merge it with the closest cluster
            cluster_sizes = [len(idxs) for idxs in cluster_idxs]
            # In case all our clusters have less than the minimum number of samples, they will all be merged into one unique cluster.
            if np.all(np.array(cluster_sizes) < min_samples_per_cluster):
                cluster_idxs = [np.concatenate(cluster_idxs)]
                cluster_sizes = [len(cluster_idxs[0])]
                removed_mask = np.zeros(len(cluster_idxs), dtype = bool)
                self.cluster_info[i] = {
                    'class': label,
                    'n_clusters': len(cluster_idxs),
                    'cluster_sizes': np.array(cluster_sizes),
                    'cluster_idxs': cluster_idxs,
                    'cluster_centers': kmeans.cluster_centers_,
                    'kmeans_model': kmeans,
                    'removed_clusters_mask': removed_mask
                }
                continue

            # Otherwise...
            removed_mask = np.zeros(len(cluster_idxs), dtype = bool)   # Placeholder for the clusters that we will remove in the merging process
            while True:
                
                cluster_sizes = np.array([len(idxs) for idxs in cluster_idxs]).astype(float)
                active_cluster_mask = (~removed_mask) & (cluster_sizes > 0) 
                # Stopage criterium 1 - if we only have one remaining cluster
                if np.sum(active_cluster_mask) <= 1:
                    break
                # Stoppage criterium 2 - if all clusters satistfy the minimum size
                if np.all(cluster_sizes[active_cluster_mask] >= min_samples_per_cluster):
                    break

                # Find the cluster with the minimum number of samples
                masked_sizes = cluster_sizes.copy()
                masked_sizes[~active_cluster_mask] = np.inf
                min_cluster_idx = np.argmin(masked_sizes)
                cluster_sample_indices = cluster_idxs[min_cluster_idx]
                # Predict cluster distances with our model
                cluster_dists = kmeans.transform(self.X[cluster_sample_indices])
                # Remove the cluster dists for any "removed_clusters"
                cluster_dists[:, ~active_cluster_mask] = np.inf
                cluster_dists[:, min_cluster_idx] = np.inf
                # Get the closest valid cluster
                new_idx = np.argmin(cluster_dists, axis = 1)
                aux_idx = [i for i, val in enumerate(sample_indices) if val in cluster_sample_indices]
                cluster_preds[aux_idx] = new_idx
                # Put the samples in the new cluster and update cluster sizes
                for idx, sample_idx in zip(new_idx, cluster_sample_indices):
                    cluster_idxs[idx] = np.concatenate((cluster_idxs[idx], np.array([sample_idx])))
                # Removing that cluster and updating sizes
                cluster_idxs[min_cluster_idx] = np.array([])
                removed_mask[min_cluster_idx] = True
            
            # Remove all the empty clusters from the cluster_idxs and cluster_labels lists
            cluster_idxs = [idxs for idxs in cluster_idxs if len(idxs) > 0]
            cluster_sample_dists = kmeans.transform(class_samples)
            # Store the information regarding the clusters for that class
            self.cluster_info[i] = {
                'class': int(label),
                'n_clusters': len(cluster_idxs),
                'cluster_sizes': [len(idxs) for idxs in cluster_idxs],
                'cluster_idxs': cluster_idxs,
                'cluster_labels': cluster_preds,
                'cluster_center_distances': cluster_sample_dists[np.arange(cluster_sample_dists.shape[0]), cluster_preds],
                'kmeans_model': kmeans,
                'removed_clusters_mask': removed_mask
            }

        
        # Creating now a list with all clusters and their corresponding labels, to be used in subsequent steps
        cluster_labels, cluster_sample_indices = [], []
        for i, info in self.cluster_info.items():
            label = info['class']
            sample_indices = info['cluster_idxs']
            for idxs in sample_indices:
                cluster_sample_indices.append(idxs)
                cluster_labels.append(label)
        self.cluster_labels = cluster_labels
        self.cluster_sample_indices = cluster_sample_indices


    class Classifier:

        def __init__(self, cluster_class):
            self.cluster_class = cluster_class
            self.cluster_sample_indices = cluster_class.cluster_sample_indices
            self.cluster_labels = cluster_class.cluster_labels
            self.X = cluster_class.X
            self.y = cluster_class.y


        def fit_classifier(self,
                        linear_seg_configs: Union[dict, list] = dict(),
                        spline_configs: Union[dict, list] = dict()):
            """
                Function to fit our splines to the clusters created in the previous step. The function will return a list with the fitted splines for each cluster.
                Args:
                    - linear_seg_configs (dict or list): the configuration for the linear segmentation of the clusters. If a dict is provided, the same configuration will be used for all clusters. If a list is provided, it should have the same length as the number of clusters and will specify the configuration for each cluster.
                    - spline_configs (dict or list): the configuration for the spline fitting of the clusters. If a dict is provided, the same configuration will be used for all clusters. If a list is provided, it should have the same length as the number of clusters and will specify the configuration for each cluster.
            """

            # Verification step to check the types of configs
            if isinstance(linear_seg_configs, dict):
                linear_seg_configs = [linear_seg_configs] * len(self.cluster_labels)
            if isinstance(spline_configs, dict):
                spline_configs = [spline_configs] * len(self.cluster_labels)
            
            self.splines = []

            for i, (cluster_idx, lin_configs, spline_configs) in tqdm.tqdm(enumerate(zip(self.cluster_sample_indices, linear_seg_configs, spline_configs)), desc = 'Fitting splines to clusters', total = len(self.cluster_sample_indices)):
                tqdm.tqdm.write(f'Processing cluster {i} with label {self.cluster_labels[i]}')
                cluster_samples = self.X[cluster_idx]
                # Fit our SpineSegment model to the cluster samples
                spline_seg = SplineSegment(cluster_samples)
                spline_seg.define_split_points(**lin_configs)
                spline_seg.create_splines(**spline_configs)
                self.splines.append(spline_seg)

                del spline_seg


        def spline_predict(self):
            """
                Function that will return a numpy array with the predictions of our splines - for each cluster
            """
            spline_preds = []
            for spline in self.splines:
                if spline is not None:
                    spline_preds.append(spline.predict())
                else:
                    spline_preds.append(np.zeros(self.X.shape[1]))
            return np.array(spline_preds)


        def predict(self, 
                    spline_preds: np.array,
                    X: np.array,
                    metric: Union[str, callable] = 'euclidean',
                    return_distances = False,
                    **metric_kwargs):
            """
                Function that will return the predicted labels for our data, based on the fitted splines, and on a specific similarity metric 
                Args:  
                    - spline_preds (np.array): numpy array of shape (n_clusters, n_time_steps) containing the predictions of our splines for each cluster
                    - metric (str or callable): the similarity metric to use for the prediction. If a string is provided, it should be one of the following: 'euclidean', 'cosine'. If a callable is provided, it should be a function that takes two numpy arrays as input and returns a similarity score. The highest similarity score will be selected as the predicted label for each sample.
                    - return_distances (bool): whether to return the distances/similarity scores for each sample and each cluster. 
            """
            if isinstance(metric, str):
                if metric not in ["cosine", "euclidean", "minkowski", "sqeuclidean"]:  # NOTE: metrics in scipy.spatial.distance
                    raise ValueError(f'Invalid metric. Expected one of: "cosine", "euclidean", "minkowski", "sqeuclidean". Got {metric}.')
                base_metric_func = getattr(distance, metric)
                metric_func = lambda x, y: base_metric_func(x, y, **metric_kwargs)
            elif callable(metric):
                metric_func = metric
            else:
                raise ValueError(f"Invalid metric. Expected a string or a callable function. Got {type(metric)}.")
            
            distances = np.empty((X.shape[0], len(spline_preds)))

            for i, sample in enumerate(X):
                for j, spline_pred in enumerate(spline_preds):
                    distances[i, j] = metric_func(sample, spline_pred)

            predicted_cluster_indices = np.argmin(distances, axis = 1).astype(int)
            predicted_labels = [self.cluster_labels[idx] for idx in predicted_cluster_indices]
            
            if return_distances:
                return predicted_labels, distances
            else:
                return predicted_labels
