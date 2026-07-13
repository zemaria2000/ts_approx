import numpy as np
import pandas as pd
from munch import Munch
import os
import yaml
from pathlib import Path
import logging

from sktime.classification.kernel_based import RocketClassifier
from sktime.classification.interval_based import TimeSeriesForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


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
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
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

# Load autoencoder optimised hyperparameters

def load_ae_hyperparams(configs, ds_name: str, path = None):
    """
        Function that simply loads the hyperparameters for the optimised autoencoder
    """
    if path is None:
        path = os.path.join(configs.folders.optimisations, 'autoencoders', ds_name, 'hyperparams.yaml')

    try:
        with open(path, 'r') as f:
            hyperparams = Munch.fromDict(yaml.safe_load(f)).hyperparams
            batch_size = hyperparams.pop('batch_size', configs.encode_configs.fit_configs['batch_size'])
    # Otherwise, reset to default
    except:
        hyperparams = configs.encode_configs.dr_hyperparams
        batch_size = configs.encode_configs.fit_configs.batch_size

    return hyperparams, batch_size


def load_explanation_hyperparams(configs, ds_name: str, path = None):
    """
        Function that simply loads the hyperparameters for the optimised explanation module
    """
    if path is None:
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


def encode_data(encoder, X):
    """
        Function to encode the data using the encoder part of the autoencoder model
    """
    return encoder.predict(X)

def decode_data(decoder, encoded_X):
    """
        Function to decode the data using the decoder part of the autoencoder model
    """
    return decoder.predict(encoded_X)

def base_bb_models(seed: int = 42):
    """
        Function to return a list of base black-box models to be used in the experiments
    """

    # Black-box model list - configs
    bb_models = {
            'rocket': RocketClassifier(rocket_transform = 'minirocket',
                                random_state = seed),
            'stsf': TimeSeriesForestClassifier(random_state = seed),
            'logreg': LogisticRegression(max_iter = 100,
                                                    penalty = None,
                                                    ),
            'gaussian': GaussianNB(),
            'dt': DecisionTreeClassifier(criterion = 'gini',
                                                splitter = 'best',
                                                max_depth = 3),
            'svm': SVC(kernel = 'linear', gamma = 'auto')
    }

    return bb_models