"""
    Based on the performance of the black-box classifier on the datasets, we should filter our target datasets for the experiments...
"""

import pandas as pd
import yaml
from decode_ts.utils import load_configs, get_logger
import os


def _load_ds_info():

    configs = load_configs()
    original_ds_path = configs.folders.datasets

    # Loading the df with information about the datasets
    ds_info_path = os.path.join(original_ds_path, "DataSummary.xlsx")
    ds_info = pd.read_excel(ds_info_path)
    # Processing the info df
    target_cols = ['Name', 'Train ', 'Test ', 'Class', 'Length']
    df = ds_info[target_cols]
    df['Total Samples'] = df['Train '] + df['Test ']
    # Remove datasets that have varied length
    df = df[df['Length'] != 'Vary']
    df['Length'] = df['Length'].astype(int)

    return df


def main():

    logger = get_logger(__file__, logs_dir = os.path.join(os.getcwd(), 'logs'))
    logger.info("Script started")
    configs = load_configs()
    results_path = os.path.join(configs.folders.results, 'ds_definition')
    os.makedirs(results_path, exist_ok = True)

    # Filter datasets based on performance and other criteria
    # loading the information about the datasets
    ds_info = _load_ds_info()
    # ds_info['Name'] = ds_info['Name'].map(lambda x: x.lower())

    # application of filters
    filter1 = (ds_info['Class'] <= 5)
    filter2 = (ds_info['Total Samples'] >= 100) & (ds_info['Total Samples'] <= 100000)
    filter3 = (ds_info['Length'] <= 500)    
    logger.info("-------- Dataset filtering criteria --------")
    logger.info(f"Initial number of datasets: {len(ds_info)}")
    logger.info(f"[Filter1] Number of datasets with <= 5 classes: {len(ds_info[filter1])}")
    logger.info(f"[Filter2] Number of datasets with 100-100000 samples: {len(ds_info[filter2])}")
    logger.info(f"[Filter3] Number of datasets with <= 500 length: {len(ds_info[filter3])}")
    logger.info(f"Final number of datasets after filtering: {len(ds_info[filter1 & filter2 & filter3])}")

    # filtering datasets on several criteria
    filters = filter1 & filter2 & filter3 
    ds_info['Selected'] = filters.astype(int)   
    
    # Storing info about the datasets to be used + their performance
    ds_to_use = ds_info[filters]['Name'].tolist() + ['SparkTests']
    ds_to_use_lower = [ds.lower() for ds in ds_to_use]
    ds_info.to_csv(os.path.join(results_path, 'dataset_selection_info.csv'), index = False)
    with open(os.path.join(configs.folders.data, 'final_datasets.yaml'), 'w') as f:
        yaml.dump(ds_to_use_lower, f)

    name_mapping = dict(zip(ds_to_use_lower, ds_to_use))
    with open(os.path.join(configs.folders.data, 'final_datasets_name_mapping.yaml'), 'w') as f:
        yaml.dump(name_mapping, f)

    print(f'\nDataset selection completed with a total of {len(ds_to_use)} datasets selected for the experiments. Those are: {ds_to_use}')


if __name__ == '__main__':
    main()

