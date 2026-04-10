"""
    Using the two restrictions - continuity + differentiability
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from ts_approx.tree_approx import SplineSegment
from ts_approx.utils import load_configs, set_logging_config, make_serializable


if __name__ =='__main__':

    configs = load_configs()

    # 1. LOAD OUR DATA
    data = np.load(os.path.join(configs.folders.data, 'CBF', 'class_0_group.npy'))

    # Define splits based on the selected criterium
    spline_segmenter = SplineSegment(data)
    spline_segmenter.define_split_points(max_depth = 4, min_segment_len = 5, criterium = 'rdp', min_diff = 0.05)   # Criterium can be 'rdp' or 'vis-wya'
    # spline_segmenter.plot_linear_segments()


    # Create our spline segments
    spline_segmenter.create_splines(max_degree = 5, perf_criterium = 'mse', comp_criterium = 'lin_norm', comp_penalty_term = 0.05)  
    preds = spline_segmenter.predict()
    
    # Choosing the splines + time segments
    leaf_idx = [idx for idx in range(len(spline_segmenter.LEAF)) if spline_segmenter.LEAF[idx] == 1]
    splines_to_plot = [spline_segmenter.SPLINES[idx] for idx in leaf_idx]
    t_idx_to_plot = [spline_segmenter.CURRENT_INDICES[idx] for idx in leaf_idx]


    fig, ax = spline_segmenter.plots.plot_predictions(x = spline_segmenter.t,
                                                      y_pred = preds,
                                                      y_true = spline_segmenter.y,
                                                      split_points = spline_segmenter.SPLIT_IDX)

    plt.show()