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
    data_path = os.path.join(os.getcwd(), 'data', 'ECG200')
    df = pd.read_csv(os.path.join(data_path, 'ECG200_TRAIN.tsv'), sep = '\t', header = None)
    data = df.iloc[:, 1:].values
    labels = df.iloc[:, 0].values
    time = np.arange(data.shape[1])

    # Define splits based on the selected criterium
    spline_segmenter = SplineSegment(data[0, :])
    spline_segmenter.define_split_points(max_depth = 4, min_segment_len = 5, criterium = 'rdp', min_diff = 0.05)   # Criterium can be 'rdp' or 'vis-wya'
    spline_segmenter.plot_linear_segments()


    # Create our spline segments
    spline_segmenter.create_splines(max_degree = 5, perf_criterium = 'mse', comp_criterium = 'lin_norm', comp_penalty_term = 0.05)  
    # spline_segmenter.plots.plot_tree(tree = spline_segmenter,
    #                                  plot_splines = True)

    # Conducting predictions with the resulting splines
    predictions= spline_segmenter.predict()

    # Plotting the original time series and the resulting splines
    split_idxs = np.array(spline_segmenter.SPLIT_IDX)
    fig, ax = spline_segmenter.plots.plot_predictions(x = spline_segmenter.t,
                                                      y_true = spline_segmenter.y,
                                                      y_pred = predictions,
                                                      split_points = split_idxs[~np.isnan(split_idxs)])
    plt.show()