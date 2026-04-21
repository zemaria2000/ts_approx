"""
    Creating a parameteric study where we analyse the performance of the tree-based spline segmentation + spline fitting approach with different criteria combinations!
"""

import numpy as np
import pandas as pd
import json
import os

import yaml
from ts_approx.tree_approx import SplineSegment
from ts_approx.utils import load_configs, set_logging_config, make_serializable
from munch import Munch
import tqdm
import logging

configs = load_configs()
set_logging_config(file_name = 'parameteric_study')
logger = logging.getLogger('tree_rdp')
logger.info('Starting parameteric study for tree-based spline segmentation and fitting approach!')

# Parameters for this study
perf_criteria = ['mae', 'mse', 'rmse']
comp_criteria = ['lin', 'lin_norm', 'quad', 'quad_norm', 'ln', 'exp']
lambda_comp_criteria = [0.01, 0.05, 0.1, 0.5, 1.0]
split_criteria = ['rdp', 'vis-wya']


# Loading 5 random samples from the dataset
data_path = os.path.join(os.getcwd(), 'data', 'ECG200')
df = pd.read_csv(os.path.join(data_path, 'ECG200_TRAIN.tsv'), sep = '\t', header = None)
data = df.iloc[:, 1:].values
labels = df.iloc[:, 0].values
time = np.arange(data.shape[1])
N = 5
rng = np.random.default_rng(seed = 42)  # For reproducibility
random_idxs = rng.choice(data.shape[0], size = N, replace = False)
random_samples = data[random_idxs]
run_info = Munch()
run_id = 1
max_degree = 4
runs = []


if __name__ == '__main__':

    for splt_crit in tqdm.tqdm(split_criteria, leave = True, desc = 'Split criteria'):

        for perf_crit in tqdm.tqdm(perf_criteria, leave = False, desc = 'Performance criteria', position = 1):

            for comp_crit in tqdm.tqdm(comp_criteria, leave = False, desc = 'Complexity criteria', position = 2):

                for lambda_comp in tqdm.tqdm(lambda_comp_criteria, leave = False, desc = 'Lambda criteria', position = 3):

                    for i, sample in tqdm.tqdm(enumerate(random_samples), total=len(random_samples), leave = False, desc = 'Samples', position = 4):
                
                        logger.info(f'Starting run {run_id} with split criterium: {splt_crit}, performance criterium: {perf_crit}, complexity criterium: {comp_crit}, lambda complexity criterium: {lambda_comp}, for sample id: {i}')

                        # Define splits based on the selected criterium
                        spline_segmenter = SplineSegment(sample)
                        spline_segmenter.define_split_points(max_depth = 4, min_segment_len = 5, criterium = splt_crit, min_diff = 0.05)   # Criterium can be 'rdp' or 'vis-wya'

                        # Create and evaluate different degrees splines
                        spline_segmenter.create_splines(max_degree = max_degree, perf_criterium = perf_crit, comp_criterium = comp_crit, comp_penalty_term = lambda_comp)

                        # Retrieve relevant information about this specific run
                        run_info.base_configs = Munch()
                        run_info.base_configs.sample_id = i
                        run_info.base_configs.split_criterium = splt_crit
                        run_info.base_configs.performance_criterium = perf_crit
                        run_info.base_configs.complexity_criterium = comp_crit
                        run_info.base_configs.lambda_complexity = lambda_comp

                        # Retrieve now information about the split indexes
                        run_info.split_info = Munch()
                        run_info.split_info.split_indexes = spline_segmenter.CURRENT_INDICES
                        run_info.split_info.leaf_nodes = spline_segmenter.LEAF
                        # Creating the splines coefficients
                        run_info.split_info.spline_coeffs = np.empty((len(spline_segmenter.LEAF), max_degree + 1), dtype = object)
                        for j in range(len(spline_segmenter.LEAF)):
                            if spline_segmenter.LEAF[j]:  # If it's a leaf node, we have the spline coefficients
                                try:   # For the np.poly1d objects
                                    coeffs = np.asarray(spline_segmenter.SPLINES[j].c)
                                except:
                                    coeffs = np.asarray(spline_segmenter.SPLINES[j].__defaults__[0])
                                if coeffs.size == max_degree + 1:
                                    run_info.split_info.spline_coeffs[j, :] = coeffs
                                else:
                                    out_aux = np.full((max_degree + 1,), 0, dtype = object)
                                    out_aux[(max_degree + 1 - coeffs.size):] = coeffs
                                    run_info.split_info.spline_coeffs[j, :] = out_aux   
                        run_info.split_info.spline_coeffs = run_info.split_info.spline_coeffs.tolist()  # Convert to list for JSON serialization
                        
                        # Finally, retrieve the performance of the spline
                        # Spline predictions
                        preds = spline_segmenter.predict()
                        # Gathering some performance indicators
                        run_info.performance = Munch()
                        run_info.performance.mae = np.mean(np.abs(preds - sample))
                        run_info.performance.mse = np.mean((preds - sample) ** 2)
                        run_info.performance.rmse = np.sqrt(run_info.performance.mse)

                        # Append the run information to a list of runs, to then be stored as an entire json file
                        runs.append(run_info.copy())

    # Storing the run information as a json file
    path = os.path.join(configs.folders.results, 'parameteric_study')
    os.makedirs(path, exist_ok = True)
    runs = make_serializable(runs)
    with open(os.path.join(path, 'parameteric_study_results.json'), 'w') as f:
        json.dump(runs, f, indent = 4)




