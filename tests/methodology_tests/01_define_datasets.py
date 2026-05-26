"""
    Script where we will be defining the datasets that we will be using for the remaining tests
"""

import numpy as np
import pandas as pd
import os
from ts_approx.utils import load_configs
import yaml

configs = load_configs()


if __name__ == '__main__':

    data_path = configs.folders.data
    results_path = configs.folders.results

    # Loading the dfs
    ds_info = pd.read_excel("D:/Datasets/TSC/DataSummary.xlsx")
    results = pd.read_csv(os.path.join(results_path, '00_methodology_tests', 'baseline_performance', 'baseline_performance.csv'))

    # Processing the info df
    target_cols = ['Name', 'Train ', 'Test ', 'Class', 'Length']
    df = ds_info[target_cols]
    df['Total Samples'] = df['Train '] + df['Test ']
    df['Performance'] = results['mcc']

    # Remove datasets that have varied length
    df = df[df['Length'] != 'Vary']
    df['Length'] = df['Length'].astype(int)

    # Filtering our datasets based on some things:
    # 1. No more than 5 classes
    # 2. No less than 100 samples and more than 100000 samples
    # 3. Lengths lower than 500 time-steps
    # 4. Performance of the base model (from 00_performance_on_datasets.py) higher than 0.8 MCC
    
    filters = (df['Class'] <= 5) & \
              (df['Total Samples'] >= 100) & (df['Total Samples'] <= 100000) & \
              (df['Length'] <= 500) & \
              (df['Performance'] >= 0.8)
    ds_names = df[filters]['Name'].tolist()


    # Storing it into a list
    with open('datasets.yaml', 'w') as f:
        yaml.dump(ds_names, f)

    print('stop')