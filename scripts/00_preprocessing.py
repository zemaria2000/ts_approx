"""
    First script, which will conduct pre-processing for all datasets, in a consistent way, and store the pre-processed datasets for later use. This ensures all datasets are pre-processed the exact same way.
"""

import numpy as np
import pandas as pd
from ts_approx.utils import load_configs, load_df
from ts_approx.preprocessing import preprocess
import os
import tqdm

def main():
    
    configs = load_configs()
    data_path = configs.folders.data

    # Loop through datasets
    ds_list = os.listdir(data_path)

    for ds in tqdm.tqdm(ds_list):
        try:
            # Load ds
            data, labels = load_df(ds_name = ds, data_path = data_path)
            # Pre-process + store ds
            preprocess(data = data, labels = labels, ds_name = ds, store_info = True)
            tqdm.tqdm.write(f"Finished pre-processing and storing dataset: {ds}")
        except Exception as e:
            tqdm.tqdm.write(f"Error processing dataset {ds}: {e}")
            continue


if __name__ == '__main__':
    main()