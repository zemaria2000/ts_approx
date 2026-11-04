"""
    Pre-processing the different datasets
"""

import yaml
from decode_ts.utils import load_configs, load_df, set_global_seed, get_logger, load_processed_data, handle_args
from decode_ts.preprocessing import preprocess
import os
import tqdm
import argparse

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--seed", type=int, required=True, help = "Seed for reproducibility")
    parser.add_argument("-d", "--dataset", nargs = '+', help = "Whether to use a specific dataset or all", default = ['all'], type = str)
    parser.add_argument("-m", "--model", nargs = "+", help = "Whether to use a specific model or all", default = ['all'], type = str)

    return parser.parse_args()

def main(seed: int, logger, ds_name: str):
    
    configs = load_configs()
    dataset_path = os.path.join(configs.folders.datasets, 'datasets')
    data_path = configs.folders.data

    # Open the dataset mapping file 
    with open(os.path.join(data_path, 'final_datasets_name_mapping.yaml'), 'r') as f:
        ds_name_mapping = yaml.safe_load(f)

    try:
        logger.info(f"\nProcessing dataset: {ds_name}")
        # Load ds
        data, labels = load_df(ds_name = ds_name_mapping.get(ds_name, ds_name), data_path = dataset_path)
        # Pre-process + store ds
        preprocess(data = data, 
                    labels = labels, 
                    ds_name = ds_name,
                    seed = seed, 
                    store_info = True)
        logger.info(f"Finished pre-processing and storing dataset: {ds_name}")
        data, labels, trainX, trainY, testX, testY = load_processed_data(ds_name = ds_name, seed = seed, processed_data_path = configs.folders.data)
        logger.info(f"Successfully verified the loading of pre-processed dataset: {ds_name}")
        logger.debug(f"Dataset {ds_name} - Train shape: {trainX.shape}, Test shape: {testX.shape}")
    except Exception as e:
        logger.error(f"Error processing dataset {ds_name}: {e}")


if __name__ == '__main__':


    args = parse_args()
    set_global_seed(args.seed)
    args = handle_args(args = args, configs = load_configs())

    logger = get_logger(__file__, logs_dir = os.path.join(os.getcwd(), 'logs'))
    logger.info(f"Script started with seed: {args.seed}")

    logger.info("Starting pre-processing...")

    for ds_name in tqdm.tqdm(args.dataset, desc = 'Datasets'):
        try:
            main(seed = args.seed, logger = logger, ds_name = ds_name)
        except Exception as e:
            logger.error(f"Error processing dataset {ds_name}: {e}")
            continue

    logger.info("Script finished\n\n\n\n")