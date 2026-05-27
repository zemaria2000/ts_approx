import numpy as np
import pandas as pd
from munch import Munch
import os
import yaml
from pathlib import Path
import logging
from sklearn.neighbors import KNeighborsClassifier as KNN
from collections import Counter


def load_configs():
    """
        Loading the configurations from the configs.yaml file and returning them as a Munch object for easy access.
    """

    project_root = Path(__file__).resolve().parent.parent.parent
    config_path = project_root / 'configs.yaml'
    with open(config_path, 'r') as file:
        configs = Munch.fromDict(yaml.safe_load(file))
    
    # Automatically creating the folders if they do not exist
    for folder in configs.folders.values():
        folder_path = project_root / folder
        if not folder_path.exists():
            folder_path.mkdir(parents = True, exist_ok = True)
    
    return configs

def set_logging_config(level = logging.INFO,
                       file_name = None):
    """
        Setting the logging configuration for the project. This can be extended to include more complex logging setups.
        Args:
            level: The logging level to be set (default is logging.INFO).
    """

    # Creating a new logging session for each run, with a unique file name if specified
    if file_name is None:
        file_name = f"run_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.log"
    else:
        file_name = f"{file_name}.log"

    logging.basicConfig(level = level, 
                        format = '%(asctime)s - %(levelname)s - %(message)s',
                        filename = os.path.join(load_configs().folders.logs, file_name),
                        filemode = 'w')  # 'w' to overwrite the log file for each run
    
# Auxiliary function to store numpy objects in a json
def make_serializable(obj):
    if isinstance(obj, dict):
        return {k: make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [make_serializable(v) for v in obj]
    elif isinstance(obj, tuple):
        return tuple(make_serializable(v) for v in obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    else:
        return obj


def load_df(ds_name: str, data_path: str):
    """
        Function that loads the dataset from the path and returns the data and labels as the dataframe
    """

    # Load dataset
    train_df = pd.read_csv(os.path.join(data_path, ds_name, f'{ds_name}_TRAIN.tsv'), sep = '\t', header = None)
    test_df = pd.read_csv(os.path.join(data_path, ds_name, f'{ds_name}_TEST.tsv'), sep = '\t', header = None)
    data = np.concatenate((train_df.iloc[:, 1:].values, test_df.iloc[:, 1:].values), axis = 0)
    labels = np.concatenate((train_df.iloc[:, 0].values, test_df.iloc[:, 0].values), axis = 0)   

    return data, labels


def load_processed_data(ds_name: str, processed_data_path: str):
    """
        Function to load the pre-processed data from the path and return the data and labels as the dataframe
        Args:
            - ds_name (str): name of the dataset to be loaded
            - processed_data_path (str): path to the folder where the pre-processed datasets are stored
    """

    path = os.path.join(processed_data_path, ds_name.lower())
    try:
        data = np.load(os.path.join(path, f'{ds_name.lower()}_data.npz'), allow_pickle = True)
    except Exception as e:
        raise FileNotFoundError(f"Processed data for dataset {ds_name} not found in path {processed_data_path}. Error: {e}")
    
    original_data, labels = data['data'], data['labels']
    trainX, trainY = data['trainX'], data['trainY']
    testX, testY = data['testX'], data['testY']
    return original_data, labels, trainX, trainY, testX, testY

##########################################################################################################################

def identify_boundary_samples(
                            encoded_X,
                            labels,
                            knn_kwargs: dict = None,
                            min_proportion: float = 0.25):
    """
        Method to identify the boundary samples in the encoded synthetic dataset through KNN.
        Args:
            - encoded_X (np.ndarray): encoded training features matrix, of shape (n_samples, n_features)
            - encoded_Y (np.ndarray): encoded training labels vector, of shape (n_samples, )
            - knn_kwargs (dict): dictionary of keyword arguments to be passed to the KNN model
            - min_proportion (float): minimum proportion of neighbours that should belong to a different class for a sample to be considered a boundary sample
        Returns:
            - boundary_samples_idx (np.ndarray): indices of the boundary samples in the encoded dataset
            - remaining_samples_idx (np.ndarray): indices of the remaining samples in the encoded dataset
            - dataset_info (dict): dictionary containing information about the distribution of classes in the neighbourhood of each sample. The keys are tuples with the class combinations, and the values are dictionaries with the count of samples for each combination and their corresponding indexes in the dataset
    """

    if knn_kwargs is None:
        knn_kwargs = dict(n_neighbors = 5, metric = 'euclidean')
    
    # Fit the knn classifier
    knn = KNN(**knn_kwargs)
    knn.fit(encoded_X, labels)

    # Get the probabilities of the neighbour classes for each sample
    probs = knn.predict_proba(encoded_X)

    # Obtain the number of samples (neighbour-wise) where at least min_proportion of the neighbours belong to a different class
    n_supported_classes = np.sum(probs >= min_proportion, axis = 1)
    boundary_mask = n_supported_classes >= 2
    boundary_samples_idx = np.where(boundary_mask)[0]
    remaining_samples_idx = np.where(~boundary_mask)[0]

    # Additionally, I will also retrieve the "groups" of samples according to their classes
    classes_per_row = [np.where(row > min_proportion)[0] for row in probs]
    class_counts = Counter(tuple(idx) for idx in classes_per_row)
    
    # Retrieve all possible class combination in our data
    all_class_combinations = list(class_counts.keys())
    probs_aux = np.where(probs > min_proportion, 1, 0)
    dataset_info = dict()
    # Iterate to retrieve the indexes of samples for each class combo
    for class_combo in all_class_combinations:
        dataset_info[class_combo] = dict()
        dataset_info[class_combo]['count'] = class_counts[class_combo]
        aux_array = np.zeros(len(np.unique(labels)), dtype = int)
        aux_array[list(class_combo)] = 1
        print(list(class_combo))
        # Find the indexes of the samples where the classes are like this
        indexes = []
        for i, prob in enumerate(probs_aux):
            if np.array_equal(prob, aux_array):
                indexes.append(i)
        dataset_info[class_combo]['indexes'] = indexes

    return boundary_samples_idx, remaining_samples_idx, dataset_info



#########################################################################################

# Load autoencoder optimised hyperparameters

def load_ae_hyperparams(configs, ds_name: str):
    """
        Function that simply loads the hyperparameters for the optimised autoencoder
    """
    path = os.path.join(configs.folders.optimisations, 'autoencoders', ds_name, 'hyperparams.yaml')

    try:
        with open(path, 'r') as f:
            hyperparams = Munch.fromDict(yaml.safe_load(f)).hyperparams
            batch_size = hyperparams.pop('batch_size', configs.encode_configs.dr_hyperparams['batch_size'])
    # Otherwise, reset to default
    except:
        hyperparams = configs.encode_configs.dr_hyperparams
        batch_size = configs.encode_configs.fit_configs.batch_size

    return hyperparams, batch_size


def load_explanation_hyperparams(configs, ds_name: str):
    """
        Function that simply loads the hyperparameters for the optimised explanation module
    """
    path = os.path.join(configs.folders.optimisations, 'exp_module', ds_name, 'hyperparams.yaml')

    try:
        with open(path, 'r') as f:
            hyperparams = Munch.fromDict(yaml.safe_load(f)).hyperparams
    # Otherwise, reset to default
    except:
        hyperparams = Munch()
        hyperparams.knn_hyperparams = configs.grouping_configs.knn_hyperparams
        hyperparams.discretization = configs.explanation_configs.discretization
        hyperparams.path_selection = configs.explanation_configs.path_selection
        hyperparams.grouping = configs.explanation_configs.grouping

    return hyperparams