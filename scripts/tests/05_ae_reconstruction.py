"""
    File that extracts the autoencoder reconstruction error results from the experiments and saves them in a csv file for a later analysis
"""

import pandas as pd
import os
from ts_approx.utils import load_configs, load_processed_data
from keras.models import load_model
import tqdm
from ts_approx.metrics import reconstruction_error_metrics

configs = load_configs()

if __name__ == '__main__':

    # Load the dataset list
    ds_list = [d for d in os.listdir(os.path.join(configs.folders.results, 'explanation_part'))]

    df = pd.DataFrame()
    results_path = os.path.join(configs.folders.results, 'ae_reconstruction_results')
    os.makedirs(results_path, exist_ok = True)

    for ds_name in tqdm.tqdm(ds_list):

        tqdm.tqdm.write(f'Processing dataset: {ds_name}')

        # Load the necessary information
        data, labels, _, _, _, _ = load_processed_data(ds_name = ds_name.lower(), processed_data_path = configs.folders.processed_data)
        autoencoder = load_model(os.path.join(configs.folders.models, ds_name.lower(), 'dr_model.keras'))

        # Reconstruction metrics
        metrics = reconstruction_error_metrics(data, autoencoder.predict(data))
        metrics['dataset'] = ds_name

        # Save the results
        aux_df = pd.DataFrame(metrics, index = [0])
        df = pd.concat([df, aux_df], ignore_index = True)
        df = df.reset_index(drop = True)
    
        tqdm.tqdm.write(str(metrics))
        
        df.to_csv(os.path.join(results_path, 'ae_reconstruction_results.csv'), index = False)