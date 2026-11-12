import argparse
from copy import deepcopy

import numpy as np
import pandas as pd
from munch import Munch
import os
import yaml
from pathlib import Path
import logging
import tqdm
from sktime.classification.kernel_based import RocketClassifier
from sktime.classification.interval_based import TimeSeriesForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier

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
        # Preventing from creating folders on D: drive 
        if "D:/" in folder:
            continue
        folder_path = project_root / folder
        if not folder_path.exists():
            folder_path.mkdir(parents = True, exist_ok = True)
    
    return configs


def get_logger(
    script_file: str,
    logs_dir: str | Path | None = None,
) -> logging.Logger:
    """
    Create a logger that writes to a separate file for each script.

    Example:
        logger = get_logger(__file__)
    """
    script_path = Path(script_file).resolve()
    script_name = script_path.stem

    # Determine logs path
    if logs_dir is None:
        logs_path = Path(__file__).resolve().parent / "logs"
    else:
        logs_path = Path(logs_dir)

    logs_path.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(script_name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    log_file = logs_path / f"{script_name}.log"

    # Check if a file handler already exists pointing specifically to *this* target path
    target_handler_exists = any(
        isinstance(h, logging.FileHandler) and Path(h.baseFilename).resolve() == log_file.resolve()
        for h in logger.handlers
    )

    # If it's not already pointing to the right file, set it up properly
    if not target_handler_exists:
        # Clear out any old/outdated file handlers so we don't write to the wrong folder
        logger.handlers = [h for h in logger.handlers if not isinstance(h, logging.FileHandler)]

        file_handler = logging.FileHandler(
            log_file,
            encoding="utf-8",
        )

        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger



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

def set_global_seed(seed: int):
    import keras
    keras.utils.set_random_seed(seed)

def handle_args(args: argparse.Namespace, 
                configs,
                ds_list: list = None,
                model_list: list = None):
    """
        Function to handle the command line arguments and set the global seed for reproducibility.
    """

    args = deepcopy(args)

    model_list = model_list if model_list is not None else list(base_bb_models(seed = 1).keys())
    ds_list = ds_list if ds_list is not None else yaml.safe_load(open(os.path.join(configs.folders.data, 'final_datasets.yaml'), 'r'))

    # handling model arguments
    if hasattr(args, 'model'):
        if args.model != ['all']:
            for model in args.model:
                if model not in model_list:
                    raise ValueError(f"Model {model} not found in the list of models to use. Please check the name and try again.")
            args.model = args.model
        else:
            args.model = model_list

    # handling dataset arguments (exactly the same principle, just a different list)
    if hasattr(args, 'dataset'):
        if args.dataset != ['all']:
            for dataset in args.dataset:
                if dataset not in ds_list:
                    raise ValueError(f"Dataset {dataset} not found in the list of datasets to use. Please check the name and try again.")
            args.dataset = args.dataset
        else:
            args.dataset = ds_list

    return args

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


def load_processed_data(ds_name: str, seed: int, processed_data_path: str):
    """
        Function to load the pre-processed data from the path and return the data and labels as the dataframe
        Args:
            - ds_name (str): name of the dataset to be loaded
            - seed (int): seed used for the pre-processing (and to store the path)
            - processed_data_path (str): path to the folder where the pre-processed datasets are stored
    """

    path = os.path.join(processed_data_path, ds_name.lower(), f'seed_{seed}')
    try:
        data = np.load(os.path.join(path, f'{ds_name.lower()}_data.npz'), allow_pickle = True)
    except Exception as e:
        raise FileNotFoundError(f"Processed data for dataset {ds_name} not found in path {processed_data_path}. Error: {e}")
    
    original_data, labels = data['data'], data['labels']
    train_idx, test_idx = data['train_idx'], data['test_idx']

    trainX, trainY = original_data[train_idx], labels[train_idx]
    testX, testY = original_data[test_idx], labels[test_idx]

    return original_data, labels, trainX, trainY, testX, testY

# Load autoencoder optimised hyperparameters

def load_ae_hyperparams(configs, ds_name: str, seed, path = None):
    """
        Function that simply loads the hyperparameters for the optimised autoencoder (path only used when the hyperparams are stored in a different location than the default one)
    """
    if path is None:
        path = os.path.join(configs.folders.optimisations, 'autoencoders', ds_name, f'seed_{seed}', 'hyperparams.yaml')

    try:
        with open(path, 'r') as f:
            hyperparams = Munch.fromDict(yaml.safe_load(f)).hyperparams
            batch_size = hyperparams.pop('batch_size', configs.encode_configs.fit_configs['batch_size'])
    # Otherwise, reset to default
    except:
        hyperparams = configs.encode_configs.dr_hyperparams
        batch_size = configs.encode_configs.fit_configs.batch_size

    return hyperparams, batch_size


def load_explanation_hyperparams(configs, ds_name: str, seed: int, path = None):
    """
        Function that simply loads the hyperparameters for the optimised explanation module
    """
    if path is None:
        path = os.path.join(configs.folders.optimisations, 'exp_module', ds_name, f"seed_{seed}", 'hyperparams.yaml')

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


def load_baseline_hyperparams(configs, ds_name: str, model_name: str, path = None):
    if path is None:
        path = os.path.join(configs.folders.optimisations, 'baseline_models', ds_name, model_name, 'hyperparams.yaml')
    try:
        with open(path, 'r') as f:
            hyperparams = Munch.fromDict(yaml.safe_load(f)).hyperparams
    except:
        hyperparams = Munch()

    return hyperparams


def encode_data(encoder, X, batch_size: int = 2000):
    """
        Function to encode the data using the encoder part of the autoencoder model
    """
    return encoder.predict(X, batch_size = batch_size)

def decode_data(decoder, encoded_X, batch_size: int = 2000):
    """
        Function to decode the data using the decoder part of the autoencoder model
    """
    return decoder.predict(encoded_X, batch_size = batch_size)

def base_bb_models(seed: int = 42):
    """
        Function to return a list of base black-box models to be used in the experiments
    """

    # Black-box model list - configs
    bb_models = {
            'rocket': RocketClassifier(rocket_transform = 'minirocket',
                                random_state = seed,
                                n_jobs = -1),
            'stsf': TimeSeriesForestClassifier(random_state = seed,
                                               n_jobs = -1),
            'logreg': LogisticRegression(max_iter = 100,
                                                    penalty = None,
                                                    random_state = seed
                                                    ),
            'gaussian': GaussianNB(),
            'dt': DecisionTreeClassifier(criterion = 'gini',
                                                splitter = 'best',
                                                max_depth = 3,
                                                random_state = seed),
            'svm': SVC(kernel = 'linear', gamma = 'auto', random_state = seed),
            # 'dummy': DummyClassifier(strategy = 'uniform', random_state = seed)
    }

    return bb_models


def load_synthetic_dataset(ds_name: str,
                 processed_data_path: str,
                 test_dataset: str = 'ess_eval'):
    """
        Auxiliary function that will load the target dataset from the ones that were created during the framework optimisation process.
    """

    synthX = np.load(os.path.join(processed_data_path, ds_name.lower(), f'{test_dataset}_dataset.npz'))['synthX']
    synth_encodedX = np.load(os.path.join(processed_data_path, ds_name.lower(), f'{test_dataset}_dataset.npz'))['synth_encodedX']

    return synthX, synth_encodedX

def batch_predict(model, X, batch_size: int = 5000):
    """
        Function to predict the labels of the data in batches to avoid memory issues
    """
    y = np.empty((X.shape[0],), dtype=np.int16)
    for start in tqdm.tqdm(range(0, X.shape[0], batch_size), desc = "Batch Predicting", unit = "batch"):
        end = min(start + batch_size, X.shape[0])
        y[start:end] = model.predict(X[start:end])
    return y


def get_or_predict(model, model_name: str, X: np.ndarray, npz_path: str | Path, batch_size: int = 5000, dtype: np.dtype = np.int16, logger: logging.Logger | None = None) -> np.ndarray:
    """
    Retrieves predictions for `model_name` from a compressed .npz archive if available.
    Otherwise, computes predictions via `batch_predict`, adds/updates them in the .npz archive, and returns the predicted labels.

    Args:
        model: Fitted black-box model implementing a `.predict()` method.
        model_name: Name of the model (key in the .npz archive).
        X: Input samples array of shape (N, ...).
        npz_path: File path to the .npz archive.
        batch_size: Batch size for `batch_predict` (default: 2000).
        dtype: Data type for storing predicted labels (default: np.int64).
        logger: Optional logger for info/debug messages.

    Returns:
        np.ndarray: Predicted labels for X.
    """
    npz_path = str(npz_path)
    if not npz_path.endswith(".npz"):
        npz_path += ".npz"

    all_preds = {}
    if os.path.exists(npz_path):
        with np.load(npz_path) as data:
            if model_name in data.files:
                if logger:
                    logger.debug(f"Loaded cached predictions for '{model_name}' from {npz_path}")
                return data[model_name]
            # Load existing predictions to preserve them when updating the archive
            all_preds = {k: data[k] for k in data.files}

    if logger:
        logger.info(f"Computing predictions for '{model_name}' on {X.shape[0]} samples (batch_size={batch_size})")

    preds = batch_predict(model = model, X = X, batch_size = batch_size).astype(dtype)
    all_preds[model_name] = preds

    os.makedirs(os.path.dirname(os.path.abspath(npz_path)), exist_ok=True)
    np.savez_compressed(npz_path, **all_preds)
    if logger:
        logger.debug(f"Saved predictions for '{model_name}' to {npz_path}")

    return preds
