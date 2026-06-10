from ts_approx.utils import load_configs
import argparse
import os
import shutil
from datetime import datetime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Example CLI for a Python project."
    )
    parser.add_argument("-n", "--experiment_name", help = "Name to store the experiment")
    return parser.parse_args()

# Method to store a particular experiment 
def store_experiment(experiment_name: str = None):
    """
        It stores a particular experiment in the 'experiments' folder.
        This saving will only be done after the experiment is finsihed, it will save (1) the models, (2) the figures, (3) the 'results' file, and (4) the processed data.
        Args:
            - experiment_name (str): Name of the experiment to be stored.
    """

    configs = load_configs()

    # Instantiating the experiment folder
    if experiment_name is None:
        experiment_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    destination_path = os.path.join(configs.folders.experiments, experiment_name)
    os.makedirs(destination_path, exist_ok = True)

    # Copying the contents of the target folders to the destination path
    shutil.copytree(configs.folders.models, os.path.join(destination_path, 'models'), dirs_exist_ok = True)
    shutil.copytree(configs.folders.figures, os.path.join(destination_path, 'figures'), dirs_exist_ok = True)
    shutil.copytree(configs.folders.processed_data, os.path.join(destination_path, 'processed_data'), dirs_exist_ok = True)
    shutil.copytree(configs.folders.results, os.path.join(destination_path, 'results'), dirs_exist_ok = True)
    shutil.copytree(configs.folders.optimisations, os.path.join(destination_path, 'optimisations'), dirs_exist_ok = True)

    # Removing all folders/subfolders which are empty (to avoid cluttering the experiment folder)
    def isEmpty(path):
        if os.path.exists(path) and not os.path.isfile(path):
            if not os.listdir(path):
                return True
        return False
    
    # Going through all files and directories in the destination path and removing empty ones
    for root, dirs, files in os.walk(destination_path, topdown=False):
        for name in files:
            file_path = os.path.join(root, name)
            if isEmpty(file_path):
                os.remove(file_path)
        for name in dirs:
            dir_path = os.path.join(root, name)
            if isEmpty(dir_path):
                os.rmdir(dir_path)

    # Gathering the configs files
    configs_file = 'configs.yaml'
    shutil.copy(configs_file, os.path.join(destination_path, 'configs.yaml'))       
    print(f'Experiment {experiment_name} stored successfully at {destination_path}')


if __name__ == '__main__':

    args = parse_args()
    exp_name = str(args.experiment_name)

    store_experiment(exp_name)