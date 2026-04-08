import numpy as np
import pandas as pd
from munch import Munch
import os
import yaml
from pathlib import Path
import logging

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


