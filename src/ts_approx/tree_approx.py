"""
    This class will be focused on combining rdp with a tree-based segmentation approach. Basically, it will try to define a tree-based structure, but by leveraging the RDP method to find the split candidate
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import matplotlib.pyplot as plt
import visvalingamwyatt as vw
import logging
    
logger = logging.getLogger(name = 'tree_rdp')

class SplineSegment:
    
    def __init__(self, original_data):
        """
            Initial function that will create a SplineSegment object, which will represent through a series of small segments the original time series data.
            Args:
                - original_data (np.array): 1D array of original values corresponding to the time steps
        """

        self.t = np.arange(len(original_data))
        self.y = original_data
        # logger = logging.getLogger(__name__)


    #######################################################################
    ######################### AUXILIARY FUNCTIONS #########################
    #######################################################################

    def _perpendicular_distance_points(self, pt: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        """
        Computes the perpendicular distance from the points to the 
        straight line defined by the left and right point.

        Args:
            - pt (np.ndarray): numpy array with the points (x, y)
            - start (np.ndarray): the left point
            - end (np.ndarray): the right point

        Returns:
            - d (np.ndarray): the perpendicular distance from the points to the straight line defined by the left and right point
            - index (int): the index of the point with the maximum perpendicular distance
        """
        diff = end-start
        shifted = pt-start
        cross2d = diff[..., 0] * shifted[..., 1] - diff[..., 1] * shifted[..., 0]
        d = np.fabs(cross2d/np.linalg.norm(diff))
        index = np.argmax(d)
        return d, index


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


    def _spline_criterium(self, spline, spline_coeffs, target_indexes, perf_criterium = 'mse', comp_criterium = 'lin', comp_penalty_term = 0.1):
        """
            Auxiliary function to evaluate the different splines based on a selected combined performance and complexity criterium.
            Args:
                - spline: the spline function to be evaluated
                - spline_coeffs: the coefficients of the spline function, which will be used to evaluate its complexity
                - target_indexes: tuple of two integers representing the start and end indices of the time steps corresponding to the spline, relative to an original time scale
                - perf_criterium: performance criterium to select the best spline per segment (available ones are ['mse', 'rmse', 'mae']. Default is 'mse')
                - comp_criterium: complexity criterium to select the best spline per segment (available ones are ['lin', 'lin_norm', 'quad', 'qaud_norm', 'ln', 'exp']. Default is 'lin')
                - comp_penalty_term: penalty term for the complexity criterium (default is 0.1)
        """
        # Initial checks on the criteria
        if perf_criterium.lower() not in ['mse', 'rmse', 'mae']:
            raise ValueError("Invalid performance criterium. Available options are ['mse', 'rmse', 'mae']")
        if comp_criterium.lower() not in ['lin', 'lin_norm', 'quad', 'quad_norm', 'ln', 'exp']:
            raise ValueError("Invalid complexity criterium. Available options are ['lin', 'lin_norm', 'quad', 'quad_norm', 'ln', 'exp']")
        
        # 1. Performance of the spline
        start, end = target_indexes
        y_true = self.y[start:end]
        y_pred = spline(np.arange(start, end))
        if perf_criterium.lower() == 'mse':
            perf_crit = np.mean((y_true - y_pred)**2)
        elif perf_criterium.lower() == 'rmse':
            perf_crit = np.sqrt(np.mean((y_true - y_pred)**2))
        elif perf_criterium.lower() == 'mae':
            perf_crit = np.mean(np.abs(y_true - y_pred))
        
        # 2. Cmoplexity of the spline
        if comp_criterium.lower() == 'lin':
            comp_crit = len(spline_coeffs)
        elif comp_criterium.lower() == 'lin_norm':
            comp_crit = len(spline_coeffs) / (self.max_degree+1)
        elif comp_criterium.lower() == 'quad':
            comp_crit = len(spline_coeffs)**2
        elif comp_criterium.lower() == 'quad_norm':
            comp_crit = (len(spline_coeffs)/(self.max_degree+1))**2
        elif comp_criterium.lower() == 'ln':
            comp_crit = np.log(len(spline_coeffs))
        elif comp_criterium.lower() == 'exp':
            comp_crit = np.exp(-len(spline_coeffs))
        
        return perf_crit + comp_penalty_term*comp_crit


    def _predict_individual_segment(self, spline, start: int, end: int):
        """
            Auxiliary function that will allow us to predict the values of specific spline for a given segment defined by its start and end time indexes.
            Args:
                - spline: the spline function to be evaluated
                - start: integer representing the start index of the time steps corresponding to the segment, relative to an original time scale
                - end: integer representing the end index of the time steps corresponding to the segment, relative to an original time scale
        """
        # NOTE: I am using np.arange for now, but in the future, especially if the t-axis is not filled with integers, I may need to do some changes (like np.linspace(start, end, t_step))
        return spline(np.arange(start, end))

    ######################################################################
    ####################### CREATE LINEAR SEGMENTS #######################
    ######################################################################

    def rdp(self, left: int, right: int):
        """
            Function that will apply the RDP algorithm to find the point with the maximum perpendicular distance to the linear spline defined by the left and right points. This will be used to find candidate splits for our tree-based segmentation.
            Args:
                - left (int): index of the left point of the segment
                - right (int): index of the right point of the segment
                - xy_data (np.ndarray): numpy array of shape (n, 2) containing the time steps and corresponding values of the original data, which will be used to calculate the perpendicular distance to the linear spline
        """
        pt = self.xy_data[left:right]  # Points between the left and right points, which will be used to calculate the perpendicular distance to the linear spline defined by the left and right points

        # Initial verification - minimum length
        if len(pt) < self.min_segment_len:
            print(f"Segment too short: length {len(self.xy_data)} is less than minimum segment length {self.min_segment_len}. No split will be considered for this segment.")
            return None, None
        
        # # Calculate the perpendicular distance from the points to the straight line defined by the left and right point
        # d, index = self._perpendicular_distance_points(pt = pt, start = pt[0], end = pt[-1])
        # # Check if the maximum perpendicular distance is less than the minimum difference threshold
        # if d[index] < self.min_diff:
        #     return None, None
        # # Check if the resulting split would create segments that are too small
        # elif (left + index - left) < self.min_segment_len or (right - (left + index)) < self.min_segment_len:
        #     print(f"Split point at index {left + index} would create segments that are too small. No split will be considered for this segment.")
        #     return None, None
        # else:
        #     return left + index, d[index]

        iter = True
        d, _ = self._perpendicular_distance_points(pt = pt, start = pt[0], end = pt[-1])
        idx = np.argmax(d)
        while iter and idx is not None:
            if d[idx] < self.min_diff:
                return None, None
            elif (left + idx - left) < self.min_segment_len or (right - (left + idx)) < self.min_segment_len:
                # print(f"Split point at index {left + idx} would create segments that are too small. No split will be considered for this segment.")
                d[idx] = -1  # Set the distance of this point to -1 to exclude it from the next iteration
                idx = np.argmax(d)
            else:
                iter = False
        if idx is not None:
            return left + idx, d[idx]
        else:
            return None, None

    def visvalingam_wyatt(self):
        """
            Implementation of the Visvalingam-Wyatt method to generate the possible split indexes (linear interpolation of the original signal).
            Args:
                - xy_data (np.ndarray): numpy array of shape (n, 2) containing the time steps and corresponding values of the original data
        """
        # Instantiate class and extract the area thresholds
        self.vw = vw.Simplifier(self.xy_data)
        area_thresholds = self.vw.thresholds

        return area_thresholds

    def _initialise_root_node(self,
                              criterium: str = 'rdp'):
        """
            Function to initialise the root node of the tree structure, which will be used as the starting point for the expansion of the tree-based segmentation.
            Args:
                - criterium (str): the criterium to use for splitting (rdp or vis-wya, default is 'rdp')
        """
        # Initial variable checks
        self.LEFT.append(0)
        self.PARENT.append(None)
        self.DEPTH.append(0)
        self.CURRENT_INDICES.append((0, len(self.t)-1))
        
        # Implementing the rdp criterium
        if criterium == 'rdp':
            candidate_idxs = (0, len(self.t))  # Candidate split indexes for the root node, which will be used to get the new split index and the corresponding distance value
            # Get the new split index and the corresponding distance value
            new_split_idx, distance_value = self.rdp(left = candidate_idxs[0], right = candidate_idxs[1])
            if new_split_idx is None:
                raise ValueError("No valid split point found for the root node. Please consider adjusting the minimum difference threshold or the minimum segment length.")
            else:
                self.SPLIT_IDX.append(new_split_idx)
                self.LEAF.append(0)
                self.DIFFS.append(distance_value)
            logger.debug(f"Root node initialised with split index {new_split_idx} and distance value {distance_value} using RDP criterium.")
            return
        
        # Implementing the Visvalingam-Wyatt criterium
        if criterium == 'vis-wya':
            self.vis_wya_thresholds_idx = self.original_thresholds_idx.copy()
            candidate_idxs = self.vis_wya_thresholds_idx
            # Iterate to gather the new candidate split idx
            iter = True
            candidate_split_idx = candidate_idxs[0] if len(candidate_idxs) > 0 else None
            while iter and candidate_split_idx is not None:
                # Check if this split index results in valid segments, i.e., segments that comply with the min_segment_len criterium
                if np.abs(candidate_split_idx - 0) < self.min_segment_len or np.abs(len(self.t) - 1 - candidate_split_idx) < self.min_segment_len:  # NOTE: abs just to guarantee that we can use this function for both left and right segments
                    candidate_idxs = candidate_idxs[1:]  # Remove the candidate split index that does not comply with the min_segment_len criterium and move to the next one
                    candidate_split_idx = candidate_idxs[0] if len(candidate_idxs) > 0 else None
                else:
                    iter = False     
            # In case we have a valid point
            if candidate_split_idx is not None:
                self.SPLIT_IDX.append(candidate_split_idx)
                self.LEAF.append(0)
                self.DIFFS.append(np.nan) # NOTE: for now, we are not using this
                # Removing impossible indexes
                self.vis_wya_thresholds_idx = [index for index in self.vis_wya_thresholds_idx if index != candidate_split_idx]
                self.vis_wya_thresholds_idx = [index for index in self.vis_wya_thresholds_idx if np.abs((candidate_split_idx - index)) >= self.min_segment_len and np.abs(((candidate_split_idx + self.min_segment_len) - index)) >= self.min_segment_len]
            else:           
                self.SPLIT_IDX.append(np.nan)  
                self.LEAF.append(1)  
                self.DIFFS.append(np.nan)
            logger.debug(f"Root node initialised with split index {candidate_split_idx} using Visvalingam-Wyatt criterium.")
            return

    def _expand_node(self, 
                    prev_node_idx: int,
                    current_depth: int,
                    left: bool,
                    criterium: str = 'rdp'):
        """
            Function that will enable us to expand the nodes of the tree structure, depending on the selected split criterium (rdp or vis-wya). This will be used to define the split points for the tree-based segmentation.
            Args:
                - prev_node_idx (int): index of the previous node in the tree structure, which will be used to determine the current segment to be split
                - current_depth (int): current depth of the tree structure, which will be used to determine the stopping criterium for the expansion of the tree
                - left (bool): boolean indicating whether the current segment to be split is a left (True) or right (False) child of its parent segment, which will be used to determine the time indexes of the current segment to be split
                - criterium (str): the criterium to use for splitting (default is 'rdp')
        """

        # Initial variable checks
        self.LEFT.append(1 if left else 0)
        self.PARENT.append(prev_node_idx)
        self.DEPTH.append(current_depth)
        self.CURRENT_INDICES.append((self.CURRENT_INDICES[prev_node_idx][0], self.SPLIT_IDX[prev_node_idx]) if left else (self.SPLIT_IDX[prev_node_idx], self.CURRENT_INDICES[prev_node_idx][1]))
        if current_depth == self.max_depth:
            self.LEAF.append(1)
            self.SPLIT_IDX.append(np.nan)  # NaN representing no split, as we have reached the maximum depth
            self.DIFFS.append(np.nan)      # NaN representing no split, as we have reached the maximum depth
            logger.debug(f"Node at index {len(self.SPLIT_IDX)-1} marked as leaf node at maximum depth {current_depth}.")
            return
        split_idx = self.SPLIT_IDX[prev_node_idx]

        # Implementing the rdp criterium
        if criterium == 'rdp':
            candidate_idxs = (self.CURRENT_INDICES[prev_node_idx][0], split_idx+1) if left else (split_idx, self.CURRENT_INDICES[prev_node_idx][1]+1)
            # Get the new split index and the corresponding distance value
            new_split_idx, distance_value = self.rdp(left = candidate_idxs[0], right = candidate_idxs[1])
            if new_split_idx is None:
                self.SPLIT_IDX.append(np.nan)
                self.LEAF.append(1)
                self.DIFFS.append(np.nan)
                logger.debug(f"Node at index {len(self.SPLIT_IDX)-1} marked as leaf node with no valid split.")
            else:
                self.SPLIT_IDX.append(new_split_idx)
                self.LEAF.append(0)
                self.DIFFS.append(distance_value)
                logger.debug(f"Node at index {len(self.SPLIT_IDX)-1} split at index {new_split_idx} with distance value {distance_value} using RDP criterium.")
            return
        
        # Implementing the Visvalingam-Wyatt criterium
        if criterium == 'vis-wya':
            if left:
                candidate_idxs = [index for index in self.vis_wya_thresholds_idx if index < split_idx and index > self.CURRENT_INDICES[prev_node_idx][0]]   
            else:
                candidate_idxs = [index for index in self.vis_wya_thresholds_idx if index > split_idx and index < self.CURRENT_INDICES[prev_node_idx][1]]
            # Iterate to gather the new candidate split idx
            iter = True
            candidate_split_idx = candidate_idxs[0] if len(candidate_idxs) > 0 else None
            while iter and candidate_split_idx is not None:
                # Check if this split index results in valid segments, i.e., segments that comply with the min_segment_len criterium
                if np.abs(candidate_split_idx - self.CURRENT_INDICES[prev_node_idx][0]) < self.min_segment_len or np.abs(split_idx - candidate_split_idx) < self.min_segment_len:  # NOTE: abs just to guarantee that we can use this function for both left and right segments
                    candidate_idxs = candidate_idxs[1:]  # Remove the candidate split index that does not comply with the min_segment_len criterium and move to the next one
                    candidate_split_idx = candidate_idxs[0] if len(candidate_idxs) > 0 else None
                else:
                    iter = False     
            # In case we have a valid point
            if candidate_split_idx is not None:
                self.SPLIT_IDX.append(candidate_split_idx)
                self.LEAF.append(0)
                self.DIFFS.append(np.nan) # NOTE: for now, we are not using this
                # Removing impossible indexes
                self.vis_wya_thresholds_idx = [index for index in self.vis_wya_thresholds_idx if index != candidate_split_idx]
                self.vis_wya_thresholds_idx = [index for index in self.vis_wya_thresholds_idx if np.abs((candidate_split_idx - index)) >= self.min_segment_len and np.abs(((candidate_split_idx + self.min_segment_len) - index)) >= self.min_segment_len]
                logger.debug(f"Node at index {len(self.SPLIT_IDX)-1} split at index {candidate_split_idx} using Visvalingam-Wyatt criterium.")
            else:           
                self.SPLIT_IDX.append(np.nan)  
                self.LEAF.append(1)  
                self.DIFFS.append(np.nan)
                logger.debug(f"Node at index {len(self.SPLIT_IDX)-1} marked as leaf node with no valid split using Visvalingam-Wyatt criterium.")
            return
        
    def define_split_points(self,
                            max_depth: int = 3,
                            min_segment_len: int = 2,
                            criterium: str = 'rdp',
                            min_diff: float = 0.05):
        """
            Function that will allow us to create the tree-based structure by defining the split points based on the selected criterium (rdp or vis-wya).
            Args:
                - max_depth (int): maximum depth of the tree structure (default is 3)
                - min_segment_len (int): minimum length of the segments to be considered for splitting (default is 2)
                - criterium (str): the criterium to use for splitting (available options are 'rdp' and 'vis-wya', default is 'rdp')
                - min_diff (float): minimum difference for the RDP algorithm. It defines if we want to consider a split point as valid or not based on its perpendicular distance to the linear spline. The smaller the min_diff, the more split points will be considered as valid (default is 0.05). It is only applicable to the rdp algorithm
        """
        # Initial check
        if criterium not in ['rdp', 'vis-wya']:
            raise ValueError("Invalid criterium. Available options are 'rdp' and 'vis-wya'.")

        logger.debug(f"Starting the definition of split points for the tree-based segmentation process \n" \
                          f"- max_depth: {max_depth}\n" \
                          f"- min_segment_len: {min_segment_len}\n" \
                          f"- criterium: {criterium}\n" \
                          f"- min_diff: {min_diff if criterium == 'rdp' else 'N/A'}")

        # Variable initialisation
        self.max_depth = max_depth
        self.min_segment_len = min_segment_len
        self.min_diff = min_diff
        self.xy_data = np.column_stack((self.t, self.y))

        # Variable intialisation
        self.SPLIT_IDX = []             # List to store the index of the split point for each segment
        self.DEPTH = []                 # List to store the depth of each segment in the tree
        self.LEFT = []                  # List to store whether the segment is a left (1) or right (0) child of its parent segment
        self.CURRENT_INDICES = []       # List to store the current indices of the time steps that correspond to each segment
        self.LEAF = []                  # List to store whether the segment is a leaf (1) or not (0)
        self.PARENT = []                # List to store the index of the parent segment for each segment
        self.DIFFS = []                 # List to store the perpendicular distance of the split point to the linear spline of the corresponding segment       

        if criterium == 'vis-wya':
            # Calculate all the area thresholds based on the Visvalingam-Wyatt method
            area_thresholds = self.visvalingam_wyatt()
            self.original_thresholds_idx = np.argsort(area_thresholds)[:-2][::-1] # Sort the area thresholds in descending order - target points are those with the highest area

        ######## 1. ORIGINAL SPLIT ########
        self._initialise_root_node(criterium = criterium)

        ######## 2. MAIN LOOP ########
        for i in range(1, max_depth + 1):
            prev_node_indices = [index for index, value in enumerate(self.DEPTH) if value == (i - 1)]
            for idx in prev_node_indices:
                # Skip if already leaf
                if self.LEAF[idx] == 1:
                    continue
                # Process left child
                self._expand_node(prev_node_idx = idx, current_depth = i, left = True, criterium = criterium)
                # Process right child
                self._expand_node(prev_node_idx = idx, current_depth = i, left = False, criterium = criterium)

        # NOTE: Just to clear a global class auxiliary variable
        if criterium == 'vis-wya' and hasattr(self, 'vis_wya_thresholds_idx'):
            del self.vis_wya_thresholds_idx
        
        logger.info(f"Definition of split points completed. Total number of segments: {len(self.SPLIT_IDX)}. Number of leaf segments: {sum(self.LEAF)}.")


    ######################################################################
    ########################### SPLINE METHODS ###########################
    ######################################################################

    def create_splines(self, 
                       max_degree: int = 3,
                       perf_criterium: str = 'mse',
                       comp_criterium: str = 'lin',
                       comp_penalty_term: float = 0.1
                       ):
        """
            Based on the linear splines previously fitted, we will now fit new splines of the desired degree to the segments.
            Args:
                - max_degree (int): maximum degree of the splines to fit to the segments (default is 3)
                - perf_criterium (str): performance criterium to select the best spline per segment (available ones are ['mse', 'rmse', 'mae']. Default is 'mse')
                - comp_criterium (str): complexity criterium to select the best spline per segment (available ones are ['lin', 'lin_norm', 'quad', 'qaud_norm', 'ln', 'exp']. Default is 'lin')
                - comp_penalty_term (float): penalty term for the complexity criterium (default is 0.1)
        """
        
        logger.debug(f"\nStarting the creation of splines for each segment.\n" \
                            f"- max_degree: {max_degree}\n" \
                            f"- perf_criterium: {perf_criterium}\n" \
                            f"- comp_criterium: {comp_criterium}\n" \
                            f"- comp_penalty_term: {comp_penalty_term}")

        self.max_degree = max_degree

        # Instantiate the SPLINES, MSE, and DEGREE variables, which will store the best spline function foe each segment + its mse score + the degree of the polynomials, respectively
        self.SPLINES = np.empty(len(self.LEAF), dtype=object)
        self.MSE = np.empty(len(self.LEAF), dtype=object)
        self.DEGREE = np.empty(len(self.LEAF), dtype=object)

        # Select the leaf indexes, as these are the final segments to be analysed
        leaf_idxs = [idx for idx in range(len(self.LEAF)) if self.LEAF[idx] == 1]

        for idx in leaf_idxs:

            # 1. Define the segment
            start, end = self.CURRENT_INDICES[idx]

            # 1.1. Ensuring some continuity in the splines, meaning that when possible, splines will be fit to an additional two steps prior and after the segment
            # NOTE: still in development!!!
            if start - 1 >= 0:
                start -= 1
            if end + 1 < len(self.t):
                end += 1
            t_seg = np.asarray(self.t[start:end + 1], dtype=float)
            y_seg = np.asarray(self.y[start:end + 1], dtype=float)
            
            # 2. Fit various degree splines to the segment
            current_splines, current_coeffs = [], []
            for deg in range(max_degree + 1):
                if deg == 0:
                    c = np.mean(y_seg)
                    def const_model(x, c=c):
                        return np.full_like(x, c, dtype=float)
                    spline = const_model
                    current_coeffs.append([c])
                    current_splines.append(spline)
                else:
                    coeffs = np.polyfit(t_seg, y_seg, deg = deg)
                    spline = np.poly1d(coeffs)
                    current_splines.append(spline)
                    current_coeffs.append(coeffs)
        
            # 3. Evaluate the different splines based on the selected criterium
            result = []
            for coeffs, spline in zip(current_coeffs, current_splines):
                score = self._spline_criterium(spline = spline, 
                                               spline_coeffs = coeffs, 
                                               target_indexes = (start, end), 
                                               perf_criterium = perf_criterium,
                                               comp_criterium = comp_criterium,
                                               comp_penalty_term = comp_penalty_term)
                result.append(score)

            # Choosing the most appropriate spline based on the score
            best_spline_idx = np.argmin(result)
            self.SPLINES[idx] = current_splines[best_spline_idx]
            self.DEGREE[idx] = best_spline_idx
            # MSE calculation
            y_true = self.y[t_seg.astype(int)]
            y_pred = self.SPLINES[idx](t_seg)
            self.MSE[idx] = np.mean((y_true - y_pred)**2)

            logger.debug(f"Best spline for segment {idx} (time indexes {self.CURRENT_INDICES[idx][0]}-{self.CURRENT_INDICES[idx][1]}) selected with degree {best_spline_idx} and score {result[best_spline_idx]}.")

        logger.info(f"Creation of splines completed for all segments.\n")

    def predict(self):
        """
            Method that will return the predictions for the splines fitted to each segment. The goal here is to have an automated way to return the predictions from the fitted splines in a unique array, which can be used to evaluate the performance of the spline approximation of the original time-series.
        """

        # 1. Gather all splines + corresponding time indexes
        leaf_idx = [idx for idx in range(len(self.LEAF)) if self.LEAF[idx] == 1]
        splines_to_predict = [self.SPLINES[idx] for idx in leaf_idx]
        t_idx_to_predict = [self.CURRENT_INDICES[idx] for idx in leaf_idx]

        # 2. Create an array to store the predictions for each time step
        predictions = np.zeros((len(self.t), ))
        for spline, t_idx in zip(splines_to_predict, t_idx_to_predict):
            start, end = t_idx
            predictions[start:end + 1] = spline(np.arange(start, end+1))

        return predictions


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
                    self._create_linear_spline(t_idx = self.CURRENT_INDICES[leaf_idx])(self.t[self.CURRENT_INDICES[leaf_idx][0]:self.CURRENT_INDICES[leaf_idx][1]+1]), 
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

    # Define splits based on the selected criterium
    spline_segmenter = SplineSegment(data[0, :])
    spline_segmenter.define_split_points(max_depth = 3, min_segment_len = 5, criterium = 'rdp', min_diff = 0.05)   # Criterium can be 'rdp' or 'vis-wya'
    fig, ax = spline_segmenter.plot_linear_segments()
    plt.show()

    # 3. PLOT THE LINEAR SEGMENTS
    fig, ax = spline_segmenter.plot_linear_segments()
    plt.show()

    # 4. CREATE AND EVALUATE DIFFERENT DEGREES SPLINES
    spline_segmenter.create_splines(max_degree = 4, perf_criterium = 'mae', comp_criterium = 'lin_norm', comp_penalty_term = 0.05)
    preds = spline_segmenter.predict()

    # # 5. PLOTTING OUR FITTED SPLINES

    # # Choosing the splines + time segments
    # leaf_idx = [idx for idx in range(len(spline_segmenter.LEAF)) if spline_segmenter.LEAF[idx] == 1]
    # splines_to_plot = [spline_segmenter.SPLINES[idx] for idx in leaf_idx]
    # t_idx_to_plot = [spline_segmenter.CURRENT_INDICES[idx] for idx in leaf_idx]

    # fig, ax = plot_splines(spline_list = splines_to_plot, t_idx_list = t_idx_to_plot, original_data = data[0, :])
    
    
    # plt.show()

    # print('END')




    # def define_split_points_visvalingam_wyatt(self, 
    #                                           max_depth: int = 3,
    #                                           min_segment_len: int = 2):
    #     """
    #         Function focused on defining the split points for the tree-based segmentation based on the Visvalingam-Wyatt method.
    #         Args:
    #             - max_depth (int): maximum depth of the tree (default is 3)
    #             - min_segment_len (int): minimum length of the segments to be considered for splitting (default is 2)
    #     """
    #     self.max_depth = max_depth
    #     self.min_segment_len = min_segment_len
    #     self.min_diff = None
    #     self.xy_data = np.column_stack((self.t, self.y))  

    #     # Variable intialisation
    #     self.SPLIT_IDX = []             # List to store the index of the split point for each segment
    #     self.DEPTH = []                 # List to store the depth of each segment in the tree
    #     self.LEFT = []                  # List to store whether the segment is a left (1) or right (0) child of its parent segment
    #     self.CURRENT_INDICES = []       # List to store the current indices of the time steps that correspond to each segment
    #     self.LEAF = []                  # List to store whether the segment is a leaf (1) or not (0)
    #     self.PARENT = []                # List to store the index of the parent segment for each segment
    #     self.DIFFS = []                 # List to store the perpendicular distance of the split point to the linear spline of the corresponding segment

    #     # Calculate all the area thresholds based on the Visvalingam-Wyatt method
    #     area_thresholds = self.visvalingam_wyatt(xy_data = xy_data)
    #     thresholds_idx = np.argsort(area_thresholds)[:-2] # Sort the area thresholds in ascending order and get the corresponding indices of the candidate points + remove the 2 first ones as they correspond to the start and end points

    #     ######## 1. ORIGINAL SPLIT ########
    #     self.SPLIT_IDX.append(thresholds_idx[0])
    #     self.DEPTH.append(0)
    #     self.LEFT.append(0)
    #     self.CURRENT_INDICES.append((0, len(self.t)-1))
    #     self.LEAF.append(0)
    #     self.PARENT.append(None)        
    #     # self.DIFFS.append(distance_value)  

    #     # Removing the used threshold index
    #     thresholds_idx = thresholds_idx[1:]
    #     # Removing also all other possible thresholds that would create segments that are too small based on this split
    #     thresholds_idx = [index for index in thresholds_idx if (index - 0) >= self.min_segment_len and (len(self.t) - index) >= self.min_segment_len]

    #     ######## 2. MAIN LOOP ########
    #     for i in range(1, max_depth + 1):

    #         # Gathering the previous depth indices
    #         prev_depth_indices = [index for index, value in enumerate(self.DEPTH) if value == (i - 1)]

    #         for idx in prev_depth_indices:

    #             # Stopping criterium
    #             if self.LEAF[idx] == 1:
    #                 continue

    #             # Define the candidate left split points and the right candidate split points
    #             split_idx = self.SPLIT_IDX[idx]
    #             left_candidate_idxs = [index for index in thresholds_idx if index < split_idx and index > self.CURRENT_INDICES[idx][0]]
    #             right_candidate_idxs = [index for index in thresholds_idx if index > split_idx and index < self.CURRENT_INDICES[idx][1]]

    #             # 2.1. PROCESS LEFT SEGMENT
    #             self.DEPTH.append(i)
    #             self.LEFT.append(1)
    #             self.CURRENT_INDICES.append((self.CURRENT_INDICES[idx][0], split_idx))
    #             self.PARENT.append(idx)

    #             # Stopping criterium - max depth
    #             if i == self.max_depth:
    #                 self.LEAF.append(1)
    #                 self.SPLIT_IDX.append(np.nan)  # NaN representing no split, as we have reached the maximum depth
    #                 # self.DIFFS.append(np.nan)  # NaN representing no split, as we have reached the maximum depth
                
    #             else:
    #                 iter = True
    #                 candidate_split_idx = left_candidate_idxs[0] if len(left_candidate_idxs) > 0 else None
    #                 while iter and candidate_split_idx is not None:
    #                     # Check if this split index results in valid segments, i.e., segments that comply with the min_segment_len criterium
    #                     if (candidate_split_idx - self.CURRENT_INDICES[idx][0]) < self.min_segment_len or (split_idx - candidate_split_idx) < self.min_segment_len:
    #                         left_candidate_idxs = left_candidate_idxs[1:]  # Remove the candidate split index that does not comply with the min_segment_len criterium and move to the next one
    #                         candidate_split_idx = left_candidate_idxs[0] if len(left_candidate_idxs) > 0 else None
    #                     else:
    #                         iter = False
    #                 # In case we have a valid split point
    #                 if candidate_split_idx is not None:
    #                     self.SPLIT_IDX.append(candidate_split_idx)
    #                     self.LEAF.append(0)
    #                     # Removing the used threshold index
    #                     thresholds_idx = [index for index in thresholds_idx if index != candidate_split_idx]
    #                     # Removing also all other possible thresholds that would create segments that are too small based on this split
    #                     thresholds_idx = [index for index in thresholds_idx if np.abs((candidate_split_idx - index)) >= self.min_segment_len and np.abs(((candidate_split_idx + self.min_segment_len) - index)) >= self.min_segment_len]
    #                 else:
    #                     self.SPLIT_IDX.append(np.nan)  # NaN representing no valid split
    #                     self.LEAF.append(1)  # This segment becomes a LEAF, given no further split points can be found    
                    
    #             # 2.2. PROCESS RIGHT SEGMENT
    #             self.DEPTH.append(i)
    #             self.LEFT.append(0)
    #             self.CURRENT_INDICES.append((split_idx, self.CURRENT_INDICES[idx][1]))
    #             self.PARENT.append(idx)

    #             # Stopping criterium - max depth
    #             if i == self.max_depth:
    #                 self.LEAF.append(1)
    #                 self.SPLIT_IDX.append(np.nan)  # NaN representing no split, as we have reached the maximum depth
    #                 # self.DIFFS.append(np.nan)  # NaN representing no split, as we have reached the maximum depth
                
    #             else:
    #                 iter = True
    #                 candidate_split_idx = right_candidate_idxs[0] if len(right_candidate_idxs) > 0 else None
    #                 while iter and candidate_split_idx is not None:
    #                     # Check if this split index results in valid segments, i.e., segments that comply with the min_segment_len criterium
    #                     if (candidate_split_idx - self.CURRENT_INDICES[idx][0]) < self.min_segment_len or (candidate_split_idx - split_idx) < self.min_segment_len:
    #                         right_candidate_idxs = right_candidate_idxs[1:]  # Remove the candidate split index that does not comply with the min_segment_len criterium and move to the next one
    #                         candidate_split_idx = right_candidate_idxs[0] if len(right_candidate_idxs) > 0 else None
    #                     else:
    #                         iter = False
    #                 # In case we have a valid split point
    #                 if candidate_split_idx is not None:
    #                     self.SPLIT_IDX.append(candidate_split_idx)
    #                     self.LEAF.append(0)
    #                     # Removing the used threshold index
    #                     thresholds_idx = [index for index in thresholds_idx if index != candidate_split_idx]
    #                     # Removing also all other possible thresholds that would create segments that are too small based on this split
    #                     thresholds_idx = [index for index in thresholds_idx if np.abs((candidate_split_idx - index)) >= self.min_segment_len and np.abs(((candidate_split_idx + self.min_segment_len) - index)) >= self.min_segment_len]
    #                 else:
    #                     self.SPLIT_IDX.append(np.nan)  # NaN representing no valid split
    #                     self.LEAF.append(1)  # This segment becomes a LEAF, given no further split points can be found    


    

    # def define_split_points_rdp(self,
    #                         max_depth: int = 3, 
    #                         min_segment_len: int = 2, 
    #                         min_diff: float = 0.01):
    #     """
    #         Function focused on defining the split points for the tree-based segmentation. 
    #         Args:
    #             - max_depth (int): maximum depth of the tree (default is 3)
    #             - min_segment_len (int): minimum length of the segments to be considered for splitting (default is 2)
    #             - min_diff (float): minimum difference for the RDP algorithm. It defines if we want to consider a split point as valid or not based on its perpendicular distance to the linear spline. The smaller the min_diff, the more split points will be considered as valid (default is 0.01)
    #     """
    #     self.max_depth = max_depth
    #     self.min_segment_len = min_segment_len
    #     self.min_diff = min_diff

    #     # Variable intialisation
    #     self.SPLIT_IDX = []             # List to store the index of the split point for each segment
    #     self.DEPTH = []                 # List to store the depth of each segment in the tree
    #     self.LEFT = []                  # List to store whether the segment is a left (1) or right (0) child of its parent segment
    #     self.CURRENT_INDICES = []       # List to store the current indices of the time steps that correspond to each segment
    #     self.LEAF = []                  # List to store whether the segment is a leaf (1) or not (0)
    #     self.PARENT = []                # List to store the index of the parent segment for each segment
    #     self.DIFFS = []                 # List to store the perpendicular distance of the split point to the linear spline of the corresponding segment

    #     ######## 1. ORIGINAL SPLIT ########
    #     xy_data = np.column_stack((self.t, self.y))        
    #     index, distance_value = self.rdp(left = 0, right = len(self.t), xy_data = xy_data)
    #     if index is None:
    #         raise ValueError("No valid split point found for the original segment. Consider reducing the min_diff parameter to allow for more split points to be considered as valid.")
    #     self.SPLIT_IDX.append(index)
    #     self.DEPTH.append(0)
    #     self.LEFT.append(0)
    #     self.CURRENT_INDICES.append((0, len(self.t)-1))
    #     self.LEAF.append(0)
    #     self.PARENT.append(None)        
    #     self.DIFFS.append(distance_value)

    #     ######## 2. MAIN LOOP ########
    #     for i in range(1, max_depth + 1):
            
    #         # Gathering the previous depth indicies
    #         prev_depth_indices = [index for index, value in enumerate(self.DEPTH) if value == (i - 1)]

    #         for idx in prev_depth_indices:

    #             # Stopping criterium
    #             if self.LEAF[idx] == 1:
    #                 continue
                
    #             # Based on the best previous split, we will determine the left and right segments to fit new splines
    #             split_idx = self.SPLIT_IDX[idx]
    #             left_idxs = (self.CURRENT_INDICES[idx][0], split_idx+1)
    #             right_idxs = (split_idx, self.CURRENT_INDICES[idx][1]+1)

    #             # 2.1. PROCESS LEFT SEGMENT
    #             self.DEPTH.append(i)
    #             self.LEFT.append(1)
    #             self.CURRENT_INDICES.append((left_idxs[0], left_idxs[1]-1))
    #             self.PARENT.append(idx)  
    #             if i == self.max_depth:
    #                 self.LEAF.append(1)
    #                 self.SPLIT_IDX.append(np.nan)  # NaN representing no split, as we have reached the maximum depth
    #                 self.DIFFS.append(np.nan)  # NaN representing no split, as we
    #             else:
    #                 left_idx, left_distance_value = self.rdp(left = left_idxs[0], right = left_idxs[1], xy_data = xy_data)
    #                 # In case we have a valid split point
    #                 if left_idx is not None:
    #                     self.SPLIT_IDX.append(left_idx)
    #                     self.LEAF.append(0)
    #                     self.DIFFS.append(left_distance_value)
    #                 else:
    #                     self.SPLIT_IDX.append(np.nan)  # NaN representing no valid split
    #                     self.LEAF.append(1)  # This segment becomes a LEAF, given no further split points can be found    
    #                     self.DIFFS.append(np.nan)  # NaN representing no valid split

    #             # 2.1. PROCESS RIGHT SEGMENT
    #             self.DEPTH.append(i)
    #             self.LEFT.append(0)
    #             self.CURRENT_INDICES.append((right_idxs[0], right_idxs[1]-1))
    #             self.PARENT.append(idx)  
    #             if i == self.max_depth:
    #                 self.LEAF.append(1)
    #                 self.SPLIT_IDX.append(np.nan)  # NaN representing no split, as we have reached the maximum depth
    #                 self.DIFFS.append(np.nan)  # NaN representing no split, as we
    #             else:
    #                 right_idx, right_distance_value = self.rdp(left = right_idxs[0], right = right_idxs[1], xy_data = xy_data)
    #                 # In case we have a valid split point
    #                 if right_idx is not None:
    #                     self.SPLIT_IDX.append(right_idx)
    #                     self.LEAF.append(0)
    #                     self.DIFFS.append(right_distance_value)
    #                 else:
    #                     self.SPLIT_IDX.append(np.nan)  # NaN representing no valid split
    #                     self.LEAF.append(1)  # This segment becomes a LEAF, given no further split points can be found    
    #                     self.DIFFS.append(np.nan)  # NaN representing no valid split

    

# def predict_spline(t_idx: tuple, spline):
#     """
#         Function that can be used to conduct a prediction based on a given spline and time indexes. This can be used to reconstruct the original time-series based on the fitted splines.
#         Args:
#             - t_idx (tuple): Tuple of two integers representing the start and end indices of the time steps to be considered
#             - spline (function): the spline function to be evaluated
#     """

#     start, end = t_idx
#     t_seg = np.asarray(np.arange(start, end + 1), dtype=float)

#     return spline(t_seg)

# def plot_splines(spline_list, t_idx_list, original_data = None, **kwargs):
#     """
#         Function to plot the fitted splines for each segment. This can be used to visualise the final spline approximation of the original time-series.
#         Args:
#             - spline_list (list): list of spline functions to be plotted
#             - t_idx_list (list): list of tuples representing the start and end indices of the time steps corresponding to each spline, relative to an original time scale
#             - original_data (np.array): 1D array of original values corresponding to the time steps, which will be plotted together with the splines for comparison (default is None, meaning that only the splines will be plotted)
#             - kwargs: keyword arguments to be passed to the plotting function (e.g., colors, alpha, linewidth, etc.)
#     """

#     fig, ax = plt.subplots(figsize = (12, 4))

#     # Plotting the original data if not None
#     if original_data is not None:
#         ax.plot(np.arange(len(original_data)), original_data, color = kwargs.get('orig_color', 'blue'), alpha = kwargs.get('alpha', 1), linewidth = kwargs.get('linewidth', 1), linestyle = '--', label = 'Original')
    
#     # Plotting now the resulting splines
#     for idx, spline in zip(t_idx_list, spline_list):
#         start, end = idx
#         ax.plot(np.arange(start, end + 1), predict_spline(idx, spline), color = kwargs.get('approx_color', 'orange'), alpha = kwargs.get('alpha', 1), linewidth = kwargs.get('linewidth', 1), label = 'Fitted splines' if idx == t_idx_list[0] else None)  # We only add the label for the first spline to avoid duplicate labels in the legend
#         # Also plotting a vertical line to indicate the split points
#         ax.axvline(x = start, color = kwargs.get('split_color', 'red'), alpha = kwargs.get('alpha', 1), linestyle = '--', linewidth = kwargs.get('linewidth', 1))  # We only add the label for the first split point to avoid duplicate labels in the legend
    
#     ax.set_xlabel('Time')
#     ax.set_ylabel('Values')
#     ax.legend()

#     return fig, ax