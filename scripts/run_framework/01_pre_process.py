"""
    Pre-processing the different datasets
"""

import yaml
from decode_ts.utils import load_configs, load_df, set_global_seed, get_logger, load_processed_data
from decode_ts.preprocessing import preprocess
import os
import tqdm
import argparse

def main(seed: int, logger):
    
    configs = load_configs()
    dataset_path = configs.folders.datasets
    data_path = configs.folders.data

    # file with information on the datasets to be processed
    with open(os.path.join(configs.folders.data, 'final_datasets.yaml'), 'r') as f:
        ds_list = yaml.safe_load(f)

    for ds in tqdm.tqdm(ds_list):
        try:
            logger.info(f"\nProcessing dataset: {ds}")
            # Load ds
            data, labels = load_df(ds_name = ds, data_path = dataset_path)
            # Pre-process + store ds
            preprocess(data = data, 
                       labels = labels, 
                       ds_name = ds,
                       seed = seed, 
                       store_info = True)
            logger.info(f"Finished pre-processing and storing dataset: {ds}")
            data, labels, trainX, trainY, testX, testY = load_processed_data(ds_name = ds, seed = seed, processed_data_path = configs.folders.data)
            logger.info(f"Successfully verified the loading of pre-processed dataset: {ds}")
            logger.debug(f"Dataset {ds} - Train shape: {trainX.shape}, Test shape: {testX.shape}")
        except Exception as e:
            logger.error(f"Error processing dataset {ds}: {e}")
            continue


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('-s', '--seed', type=int, required=True)
    args = parser.parse_args()

    set_global_seed(args.seed)

    logger = get_logger(__file__, logs_dir = os.path.join(os.getcwd(), 'logs'))
    logger.info(f"Script started with seed: {args.seed}")

    logger.info("Starting pre-processing...")

    main(seed = args.seed,
         logger = logger)

    logger.info("Script finished\n\n\n\n")