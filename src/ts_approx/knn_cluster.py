"""
    New class that, based on a given classifier, will allow us to create clusters of grouped time-series samples that are similar in shape/tendencies. This will be useful for us to then apply the tree-based approximation method to each cluster separately.
    Currently, we are only supporting the KNN algorithm to create the clusters!!
"""

import numpy as np
import pandas as pd
from itertools import product
from sklearn.neighbors import KNeighborsClassifier as KNN
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import matthews_corrcoef as MCC
import tqdm
from copy import deepcopy
from scipy.spatial.distance import euclidean, cosine

class ClusterTimeSeries:

    def __init__(self, 
                 data: np.ndarray,
                 labels: np.ndarray,
                 ):
        
        self.data = data
        self.labels = labels
        self.seed = 42
        np.random.seed(self.seed)

        # if knn_model is None:
        #     self.knn_model = KNN(**knn_params)
        # else:
        #     self.knn_model = knn_model

    #######################################################################
    ######################### AUXILIARY FUNCTIONS #########################
    #######################################################################

    def _create_knn_prob_combinations(self,
                                      n_neighbors: int):
        """
            Auxiliary method that will create combinations of probabilities for the KNN algorithm, based on the (1) number of neighbors and (2) number of classes of the dataset.
        """
        prob_discrete_vals = np.arange(0, 1 + 0.0001, 1/n_neighbors)
        # Generate all viable combinations
        all_combos = np.array(list(product(prob_discrete_vals, repeat = (len(np.unique(self.labels))))))
        valid_combos = np.where(np.sum(all_combos, axis = 1) == 1)[0]

        return all_combos[valid_combos, :]
    
    def _create_stratified_split(self,
                                 n_splits: int = 5):
        """
            Auxiliary function that will create stratified splits of the dataset.
            Args:
                - n_splits: the number of splits to be created
        """
        skf = StratifiedKFold(n_splits = n_splits, shuffle = True, random_state = 42)
        train_idxs, test_idxs = [], []
        for train_idx, test_idx in skf.split(self.data, self.labels):
            train_idxs.append(train_idx)
            test_idxs.append(test_idx)

        return train_idxs, test_idxs


    #######################################################################
    ########################## ESSENTIAL METHODS ##########################
    #######################################################################    

    def identify_relevant_samples(self,
                                n_splits: int = 5,
                                knn_params: dict = {}):
        """
            Method that will create clusters of time-series samples based on the KNN algorithm, by removing one sample at a time and checking the resulting probabilities for the remaining samples. This method will be useful for us to then apply the tree-based approximation method to each cluster separately.
            Args:
                - n_splits: the number of splits to be created for the stratified split of the dataset
                - knn_params: the parameters for the KNN algorithm
            Returns:
                - relevant_samples_idx: indexes of the relevant samples for each cluster
                - perf_df: a dataframe with the performance of the KNN algorithm for each sample, before and after removing it from the training set
        """

        # 1. Create our train and test folds
        train_idxs, test_idxs = self._create_stratified_split(n_splits = n_splits)
        base_knn = KNN(**knn_params)

        perf_df = pd.DataFrame()

        # 2. Iterate over the test folds and evaluate the effect of removing each individual sample in the test fold
        for i, dummy_test_fold in tqdm.tqdm(enumerate(test_idxs), total = len(test_idxs)):

            # only use the training folds not related to this test fold
            train_folds = [train_idxs[j] for j in range(len(train_idxs)) if j != i]
            test_folds = [test_idxs[j] for j in range(len(test_idxs)) if j != i]

            # evaluate the effect of removing each individual sample in the test fold
            for sample in tqdm.tqdm(dummy_test_fold, total = len(dummy_test_fold), leave = False):
                aux_mcc_orig, aux_mcc = [], []
                for tr_fold, tt_fold in zip(train_folds, test_folds):
                    # 2.1. Assess the base performance of KNN on the test fold
                    knn_orig = deepcopy(base_knn)
                    knn_orig.fit(self.data[tr_fold], self.labels[tr_fold])
                    mcc_orig = MCC(self.labels[tt_fold], knn_orig.predict(self.data[tt_fold]))
                    aux_mcc_orig.append(mcc_orig)
                    # 2.2. Assess the performance of KNN on the test fold after removing the sample from the training fold
                    new_tr_fold = tr_fold[tr_fold != sample]
                    knn = deepcopy(base_knn)
                    knn.fit(self.data[new_tr_fold], self.labels[new_tr_fold])
                    mcc = MCC(self.labels[tt_fold], knn.predict(self.data[tt_fold]))
                    aux_mcc.append(mcc)

                    del knn_orig, knn
                
                perf_df = pd.concat((perf_df, pd.DataFrame({
                    'sample': sample,
                    'label': self.labels[sample],
                    'mcc': np.mean(aux_mcc), 
                    'mcc_orig': np.mean(aux_mcc_orig)}, index = [0])), ignore_index = True)
        
        # Sort samples by their index
        perf_df.sort_values(by = 'sample', inplace = True, ascending = True)
        perf_df.reset_index(drop = True, inplace = True)
        # Calculate a delta performance metric to identify samples with positive or negative infuence on the KNN classifier performance
        perf_df['delta_mcc'] = perf_df['mcc'] - perf_df['mcc_orig']

        # 3. Identify the relevant samples, i.e., smaples where the performance of KNN is negatively affected by their removal from the training set
        sample_status = np.empty(len(perf_df), dtype = object)
        delta_mcc = perf_df['delta_mcc'].values
        # creating a mask
        positive_mask = delta_mcc > 0
        negative_mask = delta_mcc < 0
        null_mask = delta_mcc == 0
        # assigning a status to each sample based on the mask
        sample_status[positive_mask] = 'REMOVE (noise)'
        sample_status[negative_mask] = 'KEEP'
        sample_status[null_mask] = 'REMOVE (redundant)'
        perf_df['status'] = sample_status

        # 4. Choosing only the indexes of the samples to keep
        relevant_samples_idx = perf_df[perf_df['status'] == 'KEEP']['sample'].values

        return relevant_samples_idx, perf_df
    

    def clusters_1(self,
                   relevant_samples_idx: np.ndarray):
        """
            1st approach to create clusters of time-series samples based on the KNN algorithm. In this case, we will simply remove samples that are identified as noise or redundant based on the method identify_relevant_samples, and then apply the tree-based approximation method to the remaining samples.
            Args:
                - relevant_samples_idx (np.ndarray): the indexes of the relevant samples to keep for the clustering process
        """

        # 1. Retrieve samples that are relevant and change KNN classifier performance
        relevant_samples_labels = self.labels[relevant_samples_idx]

        # Verify if there are samples from different classes in the relevant samples. Otherwise, a specific class that is not represented in the relevant samples will see its cluster being all the samples from that class...
        # 2. Conduct clustering of samples based on their class labels.
        # This process will (1) filter per class the relevant samples and (2) create clusters of samples based on their class labels
        clusters = {}
        for label in np.unique(self.labels):
            if label not in relevant_samples_labels:
                print(f'Warning: No relevant samples identified for class {label}. This class will be represented by all its samples in the resulting cluster.')
                # In this case, we will consider all samples from this class as relevant
                clusters[f'label_{label}'] = [np.where(self.labels == label)[0]]
            else:
                aux_samples = self.data[self.labels == label]
                aux_base_samples = self.data[relevant_samples_idx][self.labels[relevant_samples_idx] == label]
                aux_distances = np.empty((aux_samples.shape[0], aux_base_samples.shape[0]))
                for i, sample in enumerate(aux_samples):
                    for j, base_sample in enumerate(aux_base_samples):
                        # Using for now the euclidean distance
                        aux_distances[i, j] = euclidean(sample, base_sample)
                # Assigning each sample to the cluster of the closest relevant sample
                closest_base_sample_idx = np.argmin(aux_distances, axis = 1)
                clusters_aux = []
                for cluster in np.unique(closest_base_sample_idx):
                    clusters_aux.append(np.where(closest_base_sample_idx == cluster)[0])
                clusters[f'label_{label}'] = clusters_aux

        return clusters



    # def identify_relevant_samples_2(self,
    #                                 knn_params: dict = {}):
    #     """
    #         2nd approach to identify relevant samples for the KNN classifier. In this case, we will use prediction probabilities from a trained KNN model to identify samples that are relevant for the classification task. 
    #         Args:
    #             - knn_params: the parameters for the KNN algorithm
    #         Returns:
    #             - relevant_samples_idx: indexes of the relevant samples for each cluster
    #     """    

    #     # 1. Fit our KNN model to our dataset
    #     knn_model = KNN(**knn_params)
    #     knn_model.fit(self.data, self.labels)
    #     probs = knn_model.predict_proba(self.data)

    #     # 2. Create all our combinations of probabilities for the KNN algorithm
    #     prob_combos = self._create_knn_prob_combinations(n_neighbors = knn_model.n_neighbors)

    #     # 3. 