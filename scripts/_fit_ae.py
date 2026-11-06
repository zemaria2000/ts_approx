"""
    Just an auxiliary script to fit the autoencoders if needed, or if we want to refit a particular instance
"""

import numpy as np
from decode_ts.utils import load_configs, load_processed_data, set_global_seed, get_logger, handle_args, load_ae_hyperparams
from decode_ts.nn import build_sparse_ae
import tqdm
import argparse
import os
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.models import save_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--seed", type=int, required=True, help = "Seed for reproducibility")
    parser.add_argument("-d", "--dataset", nargs = '+', help = "Whether to use a specific dataset or all", default = ['all'], type = str)

    return parser.parse_args()


if __name__ == '__main__':

    args = parse_args()
    set_global_seed(args.seed)

    # general configs
    configs = load_configs()

    args = handle_args(args = args, configs = configs)

    logger = get_logger(__file__, logs_dir = configs.folders.logs)
    logger.info(f"Script started with seed: {args.seed}")

    for ds_name in tqdm.tqdm(args.dataset, desc = 'Dataset'):

        logger.info(f"Starting autoencoder optimisation for dataset: {ds_name}")

        model_path = os.path.join(configs.folders.models, ds_name, f'seed_{args.seed}')
        results_path = os.path.join(configs.folders.results, 'autoencoder_history', ds_name, f'seed_{args.seed}') 
        os.makedirs(model_path, exist_ok = True)
        os.makedirs(results_path, exist_ok = True)

        # fitting the best autoencoder 
        X, _, _, _, _, _ = load_processed_data(ds_name, args.seed, configs.folders.data)
        ae_hyperparams, ae_batch_size = load_ae_hyperparams(configs = configs, ds_name = ds_name, seed = args.seed)
        ae, _, _ = build_sparse_ae(input_shape = (X.shape[1], ),
                                   **ae_hyperparams)
        history = ae.fit(X, X,
               epochs = int(configs.encode_configs.fit_configs.epochs),
               batch_size = ae_batch_size,
               validation_split = float(configs.encode_configs.fit_configs.validation_split),
               verbose = 1,
               shuffle = True,
               callbacks = [EarlyStopping(monitor = 'val_loss', patience = int(configs.encode_configs.fit_configs.callbacks.early_stopping.patience), restore_best_weights = True), ReduceLROnPlateau(monitor = 'val_loss', factor = 0.5, patience = 5, min_lr = 1e-6, mode = 'min', verbose = 1)])
        save_model(ae, os.path.join(model_path, 'autoencoder.keras'))
        np.save(os.path.join(results_path, 'dr_history.npy'), np.vstack((history.history['loss'], history.history['val_loss'])))

        logger.info(f"Finished fitting the autoencoder for dataset: {ds_name}. Model stored at: {model_path}, history stored at: {results_path}")
        
    logger.info("Script finished\n\n\n\n")


