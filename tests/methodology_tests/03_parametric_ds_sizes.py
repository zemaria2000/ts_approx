"""
    Script focused on testing the grid coverage for datasets with different dimensions. The goal is to determine a good processing time + coverage synthetic dataset size depending on the number of encoded dimsneions by the Autoencoder
"""

import numpy as np
import pandas as pd
from ess.nn import FaissFlatL2NN
from ess.utils import calculate_grid_coverage
from ess.ess import esa
import os, yaml
from munch import Munch
from ts_approx.utils import load_configs
import tqdm




if __name__ == '__main__':

    configs = load_configs()
    seed = int(configs.general_configs.seed)
    np.random.seed(seed)
    results_path = os.path.join(configs.folders.results, '01_methodology_tests', 'parametric_ds_sizes')
    os.makedirs(results_path, exist_ok = True)

    # Study configs 
    encoded_dims = np.arange(2, 9, 1)
    ds_sizes = np.array([100, 500, 1000, 5000, 10000, 25000, 50000, 100000, 250000])
    grid = 20
    feature_bounds = (-1.0, 1.0)

    results_df = pd.DataFrame()

    for e_dim in tqdm.tqdm(encoded_dims, desc = 'Encoded dimensions'):
        
        for ds_size in tqdm.tqdm(ds_sizes, desc = 'Dataset size', leave = False):
            
            tqdm.tqdm.write(f'Processing encoded dimension {e_dim} with dataset size {ds_size}...')

            # Create dummy points to use as the baseline
            n_dummy_points = int(0.01 * ds_size)
            base_data = np.random.uniform(low = feature_bounds[0], high = feature_bounds[1], size = (n_dummy_points, e_dim))

            # Create the synthetic dataset using ESS 
            per_feature_bounds = np.tile(np.array(feature_bounds).reshape(1, -1), (e_dim, 1))
            sampler = FaissFlatL2NN(dimension = int(e_dim), seed = seed)
            synthetic_data = esa(
                samples = base_data,
                bounds = per_feature_bounds,
                n = ds_size,
                nn_instance = sampler)
            
            # Evaluate the grid coverage
            coverage = calculate_grid_coverage(points = synthetic_data, bounds = per_feature_bounds, grid = grid)

            # Save results
            aux_df = pd.DataFrame({
                'encoded_dim': e_dim,
                'dataset_size': ds_size,
                'grid_coverage': coverage
            }, index = [0])
            results_df = pd.concat((results_df, aux_df), ignore_index = True)
            results_df = results_df.reset_index(drop = True)
            results_df.to_csv(os.path.join(results_path, 'grid_coverage_results.csv'), index = False)

            tqdm.tqdm.write(f'Encoded Dim: {e_dim} | Dataset size: {ds_size} | Grid coverage: {coverage} \n')

            # Verification
            if coverage >= 0.95:
                tqdm.tqdm.write(f'--> Coverage threshold reached for encoded dimension {e_dim} with dataset size {ds_size}. Stopping search for this dimension. \n\n')
                break