from ts_approx.utils import load_configs
import os
import shutil

def clear_folders():
    """
        It clears folders before running a new experiment, to avoid confusion with the results of the previous experiment. It will clear (1) the models, (2) the figures, (3) the 'results' file, and (4) the processed data.
    """
    configs = load_configs()

    # Clearing the contents of the target folders
    for folder in [configs.folders.models, configs.folders.figures, configs.folders.processed_data, configs.folders.results, configs.folders.optimisations]:
        for filename in os.listdir(folder):
            if filename == ".gitkeep":
                continue
            file_path = os.path.join(folder, filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.unlink(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f'Failed to delete {file_path}. Reason: {e}')


if __name__ == '__main__':
    clear_folders()
