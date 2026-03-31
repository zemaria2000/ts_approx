from abc import abstractmethod

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline, PPoly, make_splrep
import os
import matplotlib.pyplot as plt


def predict_spline(t_idx: tuple, spline):
    """
        Function that can be used to conduct a prediction based on a given spline and time indexes. This can be used to reconstruct the original time-series based on the fitted splines.
        Args:
            - t_idx (tuple): Tuple of two integers representing the start and end indices of the time steps to be considered
            - spline (function): the spline function to be evaluated
    """

    start, end = t_idx
    t_seg = np.asarray(np.arange(start, end + 1), dtype=float)
    # Noramlise time variable
    x_seg = t_seg - t_seg[0]
    # if x_seg[-1] > 0:
    #     x_seg = x_seg / x_seg[-1]

    return spline(x_seg)

def plot_splines(spline_list, t_idx_list, original_data = None, **kwargs):
    """
        Function to plot the fitted splines for each segment. This can be used to visualise the final spline approximation of the original time-series.
        Args:
            - spline_list (list): list of spline functions to be plotted
            - t_idx_list (list): list of tuples representing the start and end indices of the time steps corresponding to each spline, relative to an original time scale
            - original_data (np.array): 1D array of original values corresponding to the time steps, which will be plotted together with the splines for comparison (default is None, meaning that only the splines will be plotted)
            - kwargs: keyword arguments to be passed to the plotting function (e.g., colors, alpha, linewidth, etc.)
    """

    fig, ax = plt.subplots(figsize = (12, 4))

    # Plotting the original data if not None
    if original_data is not None:
        ax.plot(np.arange(len(original_data)), original_data, color = kwargs.get('orig_color', 'blue'), alpha = kwargs.get('alpha', 1), linewidth = kwargs.get('linewidth', 1), linestyle = '--', label = 'Original')
    
    # Plotting now the resulting splines
    for idx, spline in zip(t_idx_list, spline_list):
        start, end = idx
        ax.plot(np.arange(start, end + 1), predict_spline(idx, spline), color = kwargs.get('approx_color', 'orange'), alpha = kwargs.get('alpha', 1), linewidth = kwargs.get('linewidth', 1), label = 'Fitted splines' if idx == t_idx_list[0] else None)  # We only add the label for the first spline to avoid duplicate labels in the legend
        # Also plotting a vertical line to indicate the split points
        ax.axvline(x = start, color = kwargs.get('split_color', 'red'), alpha = kwargs.get('alpha', 1), linestyle = '--', linewidth = kwargs.get('linewidth', 1))  # We only add the label for the first split point to avoid duplicate labels in the legend
    
    ax.set_xlabel('Time')
    ax.set_ylabel('Values')
    ax.legend()

    return fig, ax
    

class SplineSegment:
    
    def __init__(self, original_data):
        """
            Initial function that will create a SplineSegment object, which will represent through a series of small segments the original time series data.
            Args:
                - original_data (np.array): 1D array of original values corresponding to the time steps
        """

        self.t = np.arange(len(original_data))
        self.y = original_data


    #######################################################################
    ######################### AUXILIARY FUNCTIONS #########################
    #######################################################################

    def _create_linear_spline(self, t_idx: tuple):
        """
            Function that will create a linear spline (i.e., linear interpolation) between the start and end points of the given time steps. This will be used as the initial spline to find our first candidate splits.
            Args:
                - t_idx (tuple): Tuple of two integers representing the start and end indices of the time steps to be interpolated, relative to an original time scale
        """
        p1 = self.y[t_idx[0]]
        p2 = self.y[t_idx[1]]

        m = (p2 - p1) / (self.t[t_idx[1]] - self.t[t_idx[0]])
        b = p1 - m * self.t[t_idx[0]]

        return lambda x: m * x + b

    def _spline_criterium(self,
                          spline,
                          spline_coeffs,
                          target_indexes: tuple,
                          criterium: str = 'bic'):
        """
            Function to automatically select the most appropriate spline based on a given criterium.
            Args:
                - spline (function): the spline function to be evaluated
                - spline_coeffs (np.array): the coefficients of the spline to be evaluated, which will be used to calculate the BIC if the selected criterium is 'bic'
                - target_indexes (tuple): tuple of two integers representing the start and end indices of the time steps corresponding to the segment for which we want to select the best spline, relative to an original time scale
                - criterium (str): the criterium to be used for spline selection (default is 'bic')
        """
        criterium = criterium.lower()
        if criterium not in ['aic', 'bic', 'mse', 'mae']:
            raise ValueError(
                f"Invalid criterium: {criterium}. "
                f"Available criteria are: 'aic', 'bic', 'mse', 'mae'."
            )

        start_idx, end_idx = target_indexes

        # Segment data
        t_seg = np.asarray(self.t[start_idx:end_idx + 1], dtype=float)
        y_seg = np.asarray(self.y[start_idx:end_idx + 1], dtype=float)

        n = len(y_seg)
        if n == 0:
            raise ValueError("Empty segment.")
        if n == 1 and criterium in ['aic', 'bic']:
            raise ValueError(f"{criterium.upper()} is not meaningful for a segment with only 1 point.")

        # Normalize time
        # NOTE: this is because for large segments, and especially in the BIC criterium, the constant function was always yielding better results...
        x_seg = t_seg - t_seg[0]
        # duration = x_seg[-1]
        # if duration > 0:
        #     x_seg = x_seg / duration
        # else:
        #     # Degenerate segment: all times identical
        #     x_seg = np.zeros_like(x_seg, dtype=float)

        # Predictions
        y_hat = np.asarray(spline(x_seg), dtype=float)   # NOTE: the spline should be fit to the normalized time as well!!
        # Basic errors
        resid = y_seg - y_hat
        rss = np.sum(resid ** 2)
        mse = np.mean(resid ** 2)
        mae = np.mean(np.abs(resid))
        if criterium == 'mse':
            return mse
        if criterium == 'mae':
            return mae

        # AIC and BIC
        # https://onlinelibrary.wiley.com/doi/pdf/10.1002/9781118856406.app5
        # Number of fitted parameters
        # For polynomial degree d, k = d + 1 coefficients
        k = len(np.atleast_1d(spline_coeffs))
        rss_safe = max(rss, 1e-12)

        # Gaussian-errors least-squares forms, up to an additive constant
        if criterium == 'aic':
            return n * np.log(rss_safe / n) + 2 * k
        if criterium == 'bic':
            return n * np.log(rss_safe / n) + k * np.log(n)

    #######################################################################
    #######################################################################
    #######################################################################

    def generate_candidate_splits(self, 
                                  spline,
                                  t_idx: tuple,
                                  points_to_eval: int = 5):
        """
            Function to find our candidate split indexes based on the current division. Candidate splits will be determined based on the max residual error between the spline and the original time-series
            Args:
                - points_to_eval (int): Number of candidate splits to evaluate based on the max residual error points (default is 5)
                - spline (UnivariateSpline): The fitted spline object
                - t_idx (tuple): Tuple of two integers representing the start and end indices of the time steps to be considered
        """

        # # max residual error points
        # residuals = np.abs(spline(self.t[t_idx[0]:t_idx[1] + 1]) - self.y[t_idx[0]:t_idx[1] + 1])
        # max_residual_idx = np.argsort(residuals)[-points_to_eval:] + t_idx[0]  # Get the indices of the top points_to_eval points with the highest residuals, and adjust them to the original time scale
        # candidate_splits = max_residual_idx

        candidate_splits = np.arange(t_idx[0] + 1, t_idx[1] - 1, dtype = int)  # We generate candidate splits by taking equally spaced points between the start and end indices, excluding the start and end points themselves (as they would not be valid splits)

        return candidate_splits


    def evaluate_splits(self,
                        original_spline,
                        t_idx: tuple,
                        candidate_splits,
                        min_segment_len: int = 2,
                        min_residual_error_reduction: float = 0.0):
        """
            Function that will evaluate the candidate splits by fitting a new spline to the data with each candidate split.
            Args:
                - original_spline (UnivariateSpline): The original fitted spline object
                - t_idx (tuple): Tuple of two integers representing the start and end indices of the time steps to be considered
                - candidate_splits (np.array): 1D array of indices corresponding to the candidate splits
                - min_segment_len (int): Minimum length of segments to consider (default is 2)
                - min_residual_error_reduction (float): Minimum residual error reduction to consider a split valid (default is 0, meaning that we will consider all splits that reduce the residual error, even if the reduction is very small)
        """
        split_scores = []
        
        for split_idx in candidate_splits:

            left_time = self.t[t_idx[0]:split_idx + 1]
            right_time = self.t[split_idx:t_idx[1] + 1]
            # Stopping criterium: if any of the two segments resulting from the split is too small
            if len(left_time) < min_segment_len or len(right_time) < min_segment_len:  # Need at least 2 points to fit a spline
                split_scores.append(np.nan)
                continue     

            # Fit a new spline to both our left and right segments
            left_spline = self._create_linear_spline((t_idx[0], split_idx)) 
            right_spline = self._create_linear_spline((split_idx, t_idx[1]))
            
            # Retrieve values for both splines
            left_values = left_spline(left_time)
            right_values = right_spline(right_time)

            # Evaluate our splits thorugh MSE (Mean Squared Error) between the original values and the new spline values
            original_mse = np.mean((self.y[t_idx[0]:t_idx[1] + 1] - original_spline(self.t[t_idx[0]:t_idx[1] + 1])) ** 2)
            left_mse = np.mean((self.y[t_idx[0]:split_idx + 1] - left_values) ** 2)
            right_mse = np.mean((self.y[split_idx:t_idx[1] + 1] - right_values) ** 2)
            score = original_mse - ((len(left_time)/len(self.t))*left_mse + (len(right_time)/len(self.t))*right_mse)  # We calculate the score of the split as the reduction in MSE compared to the original spline, weighted by the length of the segments
            if score < min_residual_error_reduction:  # Stopping criterium: if the split does not reduce the residual error by at least the specified minimum reduction, we consider it an invalid split and assign it a score of NaN to exclude it from being selected as the best split
                split_scores.append(np.nan)
            else:
                split_scores.append(original_mse - ((len(left_time)/len(self.t))*left_mse + (len(right_time)/len(self.t))*right_mse))
        
        # Checking if all elements in split_scores are NaN (which can happen if all candidate splits are invalid based on our stopping criterium), and if so, we return an array of NaNs to avoid errors when trying to find the best split index later on
        if np.all(np.isnan(split_scores)):
            return None

        return split_scores


    def fit(self, 
            points_to_eval: int = 5, 
            min_segment_len: int = 2, 
            max_depth: int = 3,
            min_residual_error_reduction: float = 0.0):
        """
            Main function that will perform the spline fitting process based on the DECODE pipeline. It will decompose the original time-series into linear segments, with the candidate point to split being determined by the points with the highest residual error between linear interpolation and the original time-series
            Args:
                - points_to_eval (int): Number of candidate splits to evaluate based on the max residual error points (default is 5)
                - min_segment_length (int): minimum length of the segments to consider when fitting new splines (default is 2)
                - max_depth (int): maximum depth of the tree that represents the segments (default is 3)
                - min_residual_error_reduction (float): minimum residual error reduction to consider a split valid (default is 0, meaning that we will consider all splits that reduce the residual error, even if the reduction is very small)
        """

        # Variable intialisation
        self.SPLIT_IDX = []             # List to store the index of the split point for each segment
        self.DEPTH = []                 # List to store the depth of each segment in the tree
        self.LEFT = []                  # List to store whether the segment is a left (1) or right (0) child of its parent segment
        self.CURRENT_INDICES = []       # List to store the current indices of the time steps that correspond to each segment
        self.LEAF = []                  # List to store whether the segment is a leaf (1) or not (0)
        self.PARENT = []                # List to store the index of the parent segment for each segment
        self.MSE = []        # List to store the residual error of each segment
        self.LIN_SEGS = []              # List to store the linear segments (start and end points) corresponding to each segment


        ##########################################################
        ######################## SPLIT 1 #########################
        ##########################################################
        
        # Fitting the initial spline to the original sample
        init_spline = self._create_linear_spline((0, len(self.t)-1))  # We start by fitting a linear spline to the original sample, as this will give us a first estimation of the points with the highest residual error to evaluate as candidate splits. After the first iteration, we will fit splines of the desired degree (deg) to the segments.
        # Finding the best candidate split based on the initial spline
        candidate_splits = self.generate_candidate_splits(init_spline, (0, len(self.t)-1), points_to_eval)
        split_scores = self.evaluate_splits(init_spline, (0, len(self.t)-1), candidate_splits, min_segment_len, min_residual_error_reduction)
        best_split_idx = np.nanargmax(split_scores)
        # Initial variables
        self.LEFT.append(0)
        self.DEPTH.append(0)
        self.CURRENT_INDICES.append((0, len(self.t) - 1))
        self.MSE.append(np.mean((self.y - init_spline(self.t)) ** 2))
        self.PARENT.append(None)
        self.LEAF.append(0)
        self.SPLIT_IDX.append(candidate_splits[best_split_idx])
        self.LIN_SEGS.append(init_spline)


        for i in range(1, max_depth + 1):
            
            # Gathering the previous depth indicies
            prev_depth_indices = [index for index, value in enumerate(self.DEPTH) if value == (i - 1)]

            for idx in prev_depth_indices:

                # Stopping criterium
                if self.LEAF[idx] == 1:
                    continue
                
                # Based on the best previous split, we will determine the left and right segments to fit new splines
                split_idx = self.SPLIT_IDX[idx]
                left_time = self.t[self.CURRENT_INDICES[idx][0]:split_idx + 1]
                right_time = self.t[split_idx:self.CURRENT_INDICES[idx][1] + 1]
                left_values = self.y[left_time]
                right_values = self.y[right_time]

                # Process left segment
                if len(left_time) >= min_segment_len:
                    left_spline = self._create_linear_spline((self.CURRENT_INDICES[idx][0], split_idx))
                    left_score = np.mean((left_values - left_spline(left_time)) ** 2)
                    self.MSE.append(left_score)
                    self.LIN_SEGS.append(left_spline)
                    self.LEFT.append(1)
                    self.DEPTH.append(i)
                    self.CURRENT_INDICES.append((self.CURRENT_INDICES[idx][0], split_idx))

                    if i == max_depth:  # If we have reached the maximum depth, we will not generate new candidate splits, as we will not be able to fit new splines to evaluate them
                        self.LEAF.append(1)
                        self.SPLIT_IDX.append(np.nan)  # We append NaN to indicate that we will not be able to split 

                    else:
                        # Generate a new pool of candidates for the left segment based on the new spline
                        candidate_splits = self.generate_candidate_splits(spline = left_spline, t_idx = (self.CURRENT_INDICES[idx][0], split_idx), points_to_eval = points_to_eval)
                        split_scores = self.evaluate_splits(original_spline = left_spline, t_idx = (self.CURRENT_INDICES[idx][0], split_idx), candidate_splits = candidate_splits, min_segment_len = min_segment_len, min_residual_error_reduction = min_residual_error_reduction)
                        if split_scores is None:
                            self.LEAF.append(1)
                            self.SPLIT_IDX.append(np.nan)  # If there are no valid candidate splits, we append NaN to indicate that this segment cannot be split further
                        else:
                            best_split_idx = np.nanargmax(split_scores)
                            self.SPLIT_IDX.append(candidate_splits[best_split_idx])
                            self.LEAF.append(0)

                # Process right segment
                if len(right_time) >= min_segment_len:
                    right_spline = self._create_linear_spline(t_idx = (split_idx, self.CURRENT_INDICES[idx][1]))
                    right_score = np.mean((right_values - right_spline(right_time)) ** 2)
                    self.MSE.append(right_score)
                    self.LIN_SEGS.append(right_spline)
                    self.LEFT.append(0)
                    self.DEPTH.append(i)
                    self.CURRENT_INDICES.append((split_idx, self.CURRENT_INDICES[idx][1]))

                    if i == max_depth:  # If we have reached the maximum depth, we will not generate new candidate splits, as we will not be able to fit new splines to evaluate them
                        self.LEAF.append(1)
                        self.SPLIT_IDX.append(np.nan)  # We append NaN to indicate that we will not be able to split this segment further, as we have reached the maximum depth

                    else:
                        # Generate a new pool of candidates for the right segment based on the new spline
                        candidate_splits = self.generate_candidate_splits(spline = right_spline, t_idx = (split_idx, self.CURRENT_INDICES[idx][1]), points_to_eval = points_to_eval)
                        split_scores = self.evaluate_splits(original_spline = right_spline, t_idx = (split_idx, self.CURRENT_INDICES[idx][1]), candidate_splits = candidate_splits, min_segment_len = min_segment_len, min_residual_error_reduction = min_residual_error_reduction)
                        if split_scores is None:
                            self.LEAF.append(1)
                            self.SPLIT_IDX.append(np.nan)  # If there are no valid candidate splits, we append NaN to indicate that this segment cannot be split further
                        else:
                            self.LEAF.append(0)
                            best_split_idx = np.nanargmax(split_scores)
                            self.SPLIT_IDX.append(candidate_splits[best_split_idx])


    def create_splines(self, 
                       max_degree: int = 3,
                       criterium: str = 'bic',
                       ):
        """
            Based on the linear splines previously fitted, we will now fit new splines of the desired degree to the segments.
            Args:
                - max_degree (int): maximum degree of the splines to fit to the segments (default is 3)
                - criterium (str): criterium to select the best spline per segment (default is 'bic', which corresponds to the Bayesian Information Criterion, but it could also be 'mse' for Mean Squared Error or others)
        """
        self.FINAL_SPLINES = np.empty(len(self.LEAF), dtype=object)

        # Select the leaf indexes, as these are the final segments to be analysed
        leaf_idxs = [idx for idx in range(len(self.LEAF)) if self.LEAF[idx] == 1]

        for idx in leaf_idxs:

            # Define the segment
            start, end = self.CURRENT_INDICES[idx]
            segment_time = self.t[start:end + 1]
            # Time normalisation
            t_seg = np.asarray(self.t[start:end + 1], dtype=float)
            y_seg = np.asarray(self.y[start:end + 1], dtype=float)
            x_seg = t_seg - t_seg[0]
            # if x_seg[-1] > 0:
            #     x_seg = x_seg / x_seg[-1]
            
            # Fit various degree splines to the segment
            current_splines, current_coeffs = [], []
            for deg in range(max_degree + 1):
                if deg == 0:
                    c = np.mean(y_seg)
                    def const_model(x, c=c):
                        return np.full_like(x, c, dtype=float)
                    spline = const_model
                    current_coeffs.append(c)
                    current_splines.append(spline)
                else:
                    coeffs = np.polyfit(x_seg, y_seg, deg = deg)
                    spline = np.poly1d(coeffs)
                    current_splines.append(spline)
                    current_coeffs.append(coeffs)
        
            # Evaluate spline errors
            result = []
            for coeffs, spline in zip(current_coeffs, current_splines):
                score = self._spline_criterium(spline = spline, spline_coeffs = coeffs, target_indexes = (start, end), criterium = criterium)
                result.append(score)

            # Choosing the most appropriate spline based on the MSE
            best_spline_idx = np.argmin(result)
            self.FINAL_SPLINES[idx] = current_splines[best_spline_idx]       


    ######################################################################
    ######################### PLOTTING FUNCTIONS #########################
    ######################################################################

    def plot_linear_segments(self, **kwargs):
        """
            Function to plot the tree structure of the linear segments
            Args:
                - kwargs: keyword arguments to be passed to the plotting function (e.g., colors, alpha, linewidth, etc.)
        """
        
        # Preparing the data for plotting
        leaf_idxs = [idx for idx in range(len(self.LEAF)) if self.LEAF[idx] == 1]

        # Plotting the tree structure
        fig, ax = plt.subplots(figsize = (12, 4))
        ax.plot(self.t, self.y, color = kwargs.get('orig_color', 'blue'), alpha = kwargs.get('alpha', 1), linewidth = kwargs.get('linewidth', 1), linestyle = '--', label = 'Original')

        for leaf_idx in leaf_idxs:
            ax.plot(self.t[self.CURRENT_INDICES[leaf_idx][0]:self.CURRENT_INDICES[leaf_idx][1]+1], 
                    self.LIN_SEGS[leaf_idx](self.t[self.CURRENT_INDICES[leaf_idx][0]:self.CURRENT_INDICES[leaf_idx][1]+1]), 
                    color = kwargs.get('approx_color', 'orange'), 
                    alpha = kwargs.get('alpha', 1), 
                    linewidth = kwargs.get('linewidth', 1),
                    label = 'Tree segments' if leaf_idx == leaf_idxs[0] else None)  # We only add the label for the first segment to avoid duplicate labels in the legend

        ax.set_xlabel('Time')
        ax.set_ylabel('Values')

        return fig, ax 



    
if __name__ == '__main__':

    # 1. LOAD OUR DATA
    data_path = os.path.join(os.getcwd(), 'data', 'ECG200')
    df = pd.read_csv(os.path.join(data_path, 'ECG200_TRAIN.tsv'), sep = '\t', header = None)
    data = df.iloc[:, 1:].values
    labels = df.iloc[:, 0].values
    time = np.arange(data.shape[1])

    # 2. FITTING THE SPLINE SEGMENTATION
    spline_segmenter = SplineSegment(data[0, :])
    spline_segmenter.fit(points_to_eval = 5, min_segment_len = 10, max_depth = 4, min_residual_error_reduction = 0.05)

    # 3. PLOT THE LINEAR SEGMENTS
    fig, ax = spline_segmenter.plot_linear_segments()
    plt.show()

    # 4. CREATE AND EVALUATE DIFFERENT DEGREES SPLINES
    spline_segmenter.create_splines(max_degree = 2, criterium = 'mse')


    # 5. PLOTTING OUR FITTED SPLINES

    # Choosing the splines + time segments
    leaf_idx = [idx for idx in range(len(spline_segmenter.LEAF)) if spline_segmenter.LEAF[idx] == 1]
    splines_to_plot = [spline_segmenter.FINAL_SPLINES[idx] for idx in leaf_idx]
    t_idx_to_plot = [spline_segmenter.CURRENT_INDICES[idx] for idx in leaf_idx]

    fig, ax = spline_segmenter.plot_splines(spline_list = splines_to_plot, t_idx_list = t_idx_to_plot, original_data = data[0, :])
    plt.show()