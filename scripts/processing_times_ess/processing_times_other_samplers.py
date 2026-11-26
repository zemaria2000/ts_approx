"""
    Exploring other sampling strategies, especially in terms of dataset coverage and sampling times, to benchmark against the proposed ESS approach
"""

import numpy as np
import pandas as pd
from ess.utils import calculate_grid_coverage
from ess.ess import esa, ToroidalNN
from ess.samplers import LHCSampler
import os
from decode_ts.utils import load_configs
import time
import tqdm
from scipy.stats import qmc

if __name__ == '__main__':

    # base configurations for the test
    configs = load_configs()
    results_path = os.path.join(configs.folders.results, 'processing_times')
    os.makedirs(results_path, exist_ok = True)

    # Study configurations
    dims = np.arange(2, 9, 1)
    ds_sizes = np.array([100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000, 250000])
    grid = 10 # grid to calculate coverage (a very small grid in fact)
    feature_bounds = (0.0, 1.0) # bounds for the features (replicating min-max scaling)
    seeds = np.array([29, 43, 61, 79, 97])

    sobol_jyperparams = dict(
        scramble = True,
        optimization = None
    )

    lhs_hyperparams = dict(
        scramble = True,
        optimization = None
    )

    random_results_df = pd.DataFrame()
    lhs_results_df = pd.DataFrame()
    sobol_results_df = pd.DataFrame()

    for dim in tqdm.tqdm(dims, desc = 'Processing dimensions'):
        for ds_size in tqdm.tqdm(ds_sizes, desc = 'Processing dataset sizes', leave = False):
            dim_results_random, dim_results_lhs, dim_results_sobol = [], [], []
            for seed in tqdm.tqdm(seeds, desc = 'Processing seeds', leave = False):
                np.random.seed(seed)
                # 1. Random sampling
                st = time.perf_counter()
                random_ds = np.random.uniform(low = feature_bounds[0], high = feature_bounds[1], size = (ds_size, dim))
                et = time.perf_counter()
                process_time = et - st # in seconds
                coverage = calculate_grid_coverage(points = random_ds,
                                                   bounds = np.tile(np.array(feature_bounds).reshape(1, -1), (dim, 1)),
                                                   grid = grid)
                dim_results_random.append({'process_time': process_time, 'coverage': coverage})
                # 2. LHS sampling
                lhs_sampler = qmc.LatinHypercube(d = dim, seed = seed, **lhs_hyperparams)
                st = time.perf_counter()
                lhs_ds = lhs_sampler.random(n = ds_size)
                et = time.perf_counter()
                process_time = et - st # in seconds
                coverage = calculate_grid_coverage(points = lhs_ds,
                                                   bounds = np.tile(np.array(feature_bounds).reshape(1, -1), (dim, 1)),
                                                   grid = grid)
                dim_results_lhs.append({'process_time': process_time, 'coverage': coverage})
                # 3. Sobol sampling
                sobol_sampler = qmc.Sobol(d = dim, seed = seed, **sobol_jyperparams)
                st = time.perf_counter()
                sobol_ds = sobol_sampler.random(n = ds_size)
                et = time.perf_counter()
                process_time = et - st # in seconds
                coverage = calculate_grid_coverage(points = sobol_ds,
                                                   bounds = np.tile(np.array(feature_bounds).reshape(1, -1), (dim, 1)),
                                                   grid = grid)
                dim_results_sobol.append({'process_time': process_time, 'coverage': coverage})
                
            # creating the dataframes
            aux_df_random = pd.DataFrame(dim_results_random).agg(['mean', 'std'])
            aux_df_random = aux_df_random.unstack().to_frame().T
            aux_df_random.columns = [f'{col}_{stat}' for col, stat in aux_df_random.columns]
            aux_df_random.insert(0, 'dim', dim)
            aux_df_random.insert(1, 'ds_size', ds_size)
            aux_df_lhs = pd.DataFrame(dim_results_lhs).agg(['mean', 'std'])
            aux_df_lhs = aux_df_lhs.unstack().to_frame().T
            aux_df_lhs.columns = [f'{col}_{stat}' for col, stat in aux_df_lhs.columns]
            aux_df_lhs.insert(0, 'dim', dim)
            aux_df_lhs.insert(1, 'ds_size', ds_size)
            aux_df_sobol = pd.DataFrame(dim_results_sobol).agg(['mean', 'std'])
            aux_df_sobol = aux_df_sobol.unstack().to_frame().T
            aux_df_sobol.columns = [f'{col}_{stat}' for col, stat in aux_df_sobol.columns]
            aux_df_sobol.insert(0, 'dim', dim)
            aux_df_sobol.insert(1, 'ds_size', ds_size)
            random_results_df = pd.concat([random_results_df, aux_df_random], axis = 0, ignore_index = True)
            lhs_results_df = pd.concat([lhs_results_df, aux_df_lhs], axis = 0, ignore_index = True)
            sobol_results_df = pd.concat([sobol_results_df, aux_df_sobol], axis = 0, ignore_index = True)
            # saving results
            random_results_df.to_csv(os.path.join(results_path, 'random_results.csv'), index = False)
            lhs_results_df.to_csv(os.path.join(results_path, 'lhs_results.csv'), index = False)
            sobol_results_df.to_csv(os.path.join(results_path, 'sobol_results.csv'), index = False)

