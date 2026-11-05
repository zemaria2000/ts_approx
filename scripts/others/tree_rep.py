"""
    Simple file to test the tree_approx class ability to segment the tree. Used on a sample and real dataset. Note that the spline approximations should be implemented to specific groups, not to an entire dataset...
"""

import numpy as np
import yaml
from copy import deepcopy
import os
from decode_ts.utils import load_df, load_configs, base_bb_models, set_global_seed
from decode_ts.preprocessing import preprocess
from decode_ts.nn import build_sparse_ae
from decode_ts.ess_sampler import ess_sampling
from decode_ts.explanation_module import identify_boundary_samples, fit, predict
from decode_ts.tree_approx import SplineSegment
from decode_ts.plotting import Plots
plots = Plots()
import matplotlib.pyplot as plt
from munch import Munch
import seaborn as sns

SEED = 27
DS_NAME = 'italypowerdemand'
MODEL_NAME = 'rocket'

if __name__ == '__main__':

    set_global_seed(SEED)
    configs = load_configs()
    model_dict = base_bb_models(seed = SEED)

    with open(os.path.join(configs.folders.data, 'final_datasets_name_mapping.yaml'), 'r') as f:
        ds_name_mapping = yaml.safe_load(f)

    target_fig_path = os.path.join(configs.folders.figures, 'tree_rep')
    os.makedirs(target_fig_path, exist_ok = True)

    # Pre-process the dataset
    dfX, dfY = load_df(ds_name = ds_name_mapping.get(DS_NAME, DS_NAME), data_path = os.path.join(configs.folders.datasets, 'datasets'))

    X, y, _, _, _, _ = preprocess(dfX, dfY, 
                                  ds_name = DS_NAME,
                                  seed = SEED,
                                  store_info = False)

    # Build the spline representations
    spline = SplineSegment(X)
    spline.define_split_points(
        max_depth = 3,
        min_segment_len = 4,
        min_diff = 0.02
    )
    spline.create_splines(
        max_degree = 3,
        perf_criterium = 'mse',
        comp_criterium = 'ln',
        comp_penalty_term = 0.05
    )
    final_spline = spline.predict()

    # plot the final tree
    fig, ax = plots.plot_tree(
        tree = spline,
        plot_splines = True
    )
    fig.savefig(os.path.join(target_fig_path, f'{DS_NAME}_spline_tree.png'), dpi = 300, bbox_inches = 'tight')

    print('stop')

