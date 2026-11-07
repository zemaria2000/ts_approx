"""
    This class will be focused on combining rdp with a tree-based segmentation approach. Basically, it will try to define a tree-based structure, but by leveraging the RDP method to find the split candidate
"""

import numpy as np
import matplotlib.pyplot as plt
import logging
from .opt.poly_opt import PolyCreator
from .plotting import Plots
import numba as nb

logger = logging.getLogger(name = 'tree_rdp')

@nb.njit(cache=True, fastmath=True, parallel=True)
def _agg_perp_dist_numba(t: np.ndarray, Y: np.ndarray, start: int, end: int, agg_mode: int):
    """
    Fused kernel computing perpendicular distances and aggregating directly
    without allocating (N, seg_len, 2) temporary arrays.
    agg_mode: 0: 'sum', 1: 'mean', 2: 'max'
    """
    n_samples = Y.shape[0]
    seg_len = end - start

    t_start = float(t[start])
    t_end = float(t[end - 1])
    dt = t_end - t_start

    out = np.zeros(seg_len, dtype=np.float64)

    if agg_mode == 2:  # max aggregation across samples
        out.fill(-np.inf)
        for i in range(n_samples):
            y_start = float(Y[i, start])
            y_end = float(Y[i, end - 1])
            dy = y_end - y_start
            norm = np.sqrt(dt * dt + dy * dy)
            inv_norm = 1.0 / norm if norm > 0.0 else 0.0

            for k in range(1, seg_len - 1):
                cur_t_shift = float(t[start + k]) - t_start
                cur_y_shift = float(Y[i, start + k]) - y_start
                cross2d = abs(dt * cur_y_shift - dy * cur_t_shift)
                dist = cross2d * inv_norm
                if dist > out[k]:
                    out[k] = dist
    else:  # sum (0) or mean (1) aggregation
        for k in nb.prange(1, seg_len - 1):
            cur_t_shift = float(t[start + k]) - t_start
            acc = 0.0
            for i in range(n_samples):
                y_start = float(Y[i, start])
                y_end = float(Y[i, end - 1])
                dy = y_end - y_start
                norm = np.sqrt(dt * dt + dy * dy)
                inv_norm = 1.0 / norm if norm > 0.0 else 0.0

                cur_y_shift = float(Y[i, start + k]) - y_start
                cross2d = abs(dt * cur_y_shift - dy * cur_t_shift)
                acc += cross2d * inv_norm
            out[k] = acc

        if agg_mode == 1 and n_samples > 0:
            for k in range(1, seg_len - 1):
                out[k] /= n_samples

    # Boundaries are set to -inf
    out[0] = -np.inf
    out[-1] = -np.inf

    # Manual argmax to avoid np.nanargmax typing issues in nopython mode
    best_idx = 1
    best_val = out[1]
    for k in range(2, seg_len - 1):
        if out[k] > best_val:
            best_val = out[k]
            best_idx = k

    return out, best_idx

class SplineSegment:
    
    def __init__(self, original_data):
        """
            Initial function that will create a SplineSegment object, which will represent through a series of small segments the original time series data.
            Args:
                - original_data (np.array): 1D array of original values corresponding to the time steps
        """

        if original_data.ndim == 1:
            original_data = original_data.reshape(1, -1)
        self.t = np.arange(original_data.shape[1])  # Assuming that the time steps are represented by the column indexes of the original data
        self.y = original_data
        self.plots = Plots()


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
    
    # def _perpendicular_distances_multiple_samples(self, start: int, end: int, agg: str = 'mean'):
    #     """
    #         Will compute the perpendicular distances from the points to the straight line defined by the left and right point for multiple samples, and aggregate them based on the function provided.
    #         Args:
    #             - start (int): index of the left point of the segment
    #             - end (int): index of the right point of the segment
    #             - agg (str): the aggregation method to use to aggregate the perpendicular distances of the different samples (available options for now - 'sum', 'mean', 'max')
    #     """
    #     t_seg = self.t[start:end]
    #     Y_seg = self.y[:, start:end]

    #     # Retrieve left and right points from each sample
    #     pts = np.stack([
    #         np.broadcast_to(t_seg, Y_seg.shape),
    #         Y_seg
    #     ], axis=-1)
    #     start_pts = pts[:, 0, :]
    #     end_pts = pts[:, -1, :]

    #     # Perpendicular distances
    #     diff = end_pts - start_pts
    #     shifted = pts - start_pts[:, None, :]
    #     cross2d = diff[:, None, 0] * shifted[:, :, 1] - diff[:, None, 1] * shifted[:, :, 0]    # NOTE: None automatically expands the dimensions of the array
    #     d = np.fabs(cross2d/np.linalg.norm(diff, axis = 1, keepdims = True))
    #     # First and last points do not matter, as they will always have a distance of 0, so we can set them to -inf
    #     d[:, 0] = -np.inf
    #     d[:, -1] = -np.inf

    #     # Aggregation of the distances
    #     if agg == 'sum':
    #         agg_d = np.sum(d, axis = 0)
    #     elif agg == 'mean':
    #         agg_d = np.mean(d, axis = 0)
    #     elif agg == 'max':
    #         agg_d = np.max(d, axis = 0)
        
    #     index = np.nanargmax(agg_d)

    #     return agg_d, index

    # Numba acceleration of the previous function
    def _perpendicular_distances_multiple_samples(self, start: int, end: int, agg: str = 'mean'):
            """
            Computes the aggregated perpendicular distances from samples to the segment line.
            Uses the fused Numba kernel for ~12x faster computation with O(1) memory allocations.
            """
            agg_map = {'sum': 0, 'mean': 1, 'max': 2}
            if agg not in agg_map:
                raise ValueError(f"Unknown aggregation method: {agg}. Expected 'sum', 'mean', or 'max'.")

            t_arr = self.t.astype(np.float64, copy=False)
            y_arr = self.y.astype(np.float64, copy=False)

            agg_d, index = _agg_perp_dist_numba(t_arr, y_arr, start, end, agg_map[agg])
            return agg_d, index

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


    def _spline_criterium(self, spline, spline_coeffs, target_indexes_splines, target_indexes_real, perf_criterium = 'mse', comp_criterium = 'lin', comp_penalty_term = 0.1):
        """
            Auxiliary function to evaluate the different splines based on a selected combined performance and complexity criterium.
            Args:
                - spline: the spline function to be evaluated
                - spline_coeffs: the coefficients of the spline function, which will be used to evaluate its complexity
                - target_indexes_splines: tuple of two integers representing the start and end indices of the time steps corresponding to the spline, relative to an original time scale
                - target_indexes_real: tuple of two integers representing the start and end indices of the time steps in the real data, relative to an original time scale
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
        start_spline, end_spline = target_indexes_splines
        start_real, end_real = target_indexes_real
        y_true = self.y[:, start_real:end_real]
        y_pred = spline(np.arange(start_spline, end_spline + 1))

        residuals = y_true - y_pred[None, :]
        if perf_criterium.lower() == 'mse':
            perf_crit = np.mean((residuals)**2)
        elif perf_criterium.lower() == 'rmse':
            perf_crit = np.sqrt(np.mean((residuals)**2))
        elif perf_criterium.lower() == 'mae':
            perf_crit = np.mean(np.abs(residuals))
        
        # 2. Cmoplexity of the spline
        k = len(spline_coeffs) - 1
        if comp_criterium.lower() == 'lin':
            comp_crit = k
        elif comp_criterium.lower() == 'lin_norm':
            comp_crit = k / self.max_degree
        elif comp_criterium.lower() == 'quad':
            comp_crit = k**2
        elif comp_criterium.lower() == 'quad_norm':
            comp_crit = (k/self.max_degree)**2
        elif comp_criterium.lower() == 'ln':
            comp_crit = np.log1p(k)/np.log1p(self.max_degree)
        elif comp_criterium.lower() == 'exp':
            comp_crit = np.expm1(k)/np.expm1(self.max_degree)
        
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

    def rdp(self, left: int, right: int, agg: str = 'mean'):
        """
            Previously a function that would find the optimal split point for an array, it is now being adapted to deal with several samples.
            Function that will apply the RDP algorithm to find the point with the maximum perpendicular distance to the linear spline defined by the left and right points. This will be used to find candidate splits for our tree-based segmentation.
            Args:
                - left (int): index of the left point of the segment
                - right (int): index of the right point of the segment
                - agg (str): the aggregation method to use to aggregate the perpendicular distances of the different samples (available options for now - 'sum', 'mean', 'max')
        """
        seg_len = right - left
        # Initial verification - minimum length
        if seg_len < self.min_segment_len:
            print(f"Segment too short: length {seg_len} is less than minimum segment length {self.min_segment_len}. No split will be considered for this segment.")
            return None, None
        
        iter = True
        # d, _ = self._perpendicular_distance_points(pt = pt, start = pt[0], end = pt[-1])
        d, _ = self._perpendicular_distances_multiple_samples(start = left, end = right, agg = agg)
        idx = np.nanargmax(d)
        while iter and idx is not None:
            if d[idx] < self.min_diff:
                return None, None
            elif (left + idx - left) < self.min_segment_len or (right - (left + idx)) < self.min_segment_len:
                # print(f"Split point at index {left + idx} would create segments that are too small. No split will be considered for this segment.")
                d[idx] = -1  # Set the distance of this point to -1 to exclude it from the next iteration
                idx = np.nanargmax(d)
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
        raise NotImplementedError("This function is not implemented yet. It will be implemented in the future to generate the possible split indexes based on the Visvalingam-Wyatt method.")
        # # Instantiate class and extract the area thresholds
        # self.vw = vw.Simplifier(self.xy_data)
        # area_thresholds = self.vw.thresholds

        # return area_thresholds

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
            raise NotImplementedError("The Visvalingam-Wyatt criterium is not implemented yet. It will be implemented in the future to generate the initial split index for the root node based on the Visvalingam-Wyatt method.")
            # self.vis_wya_thresholds_idx = self.original_thresholds_idx.copy()
            # candidate_idxs = self.vis_wya_thresholds_idx
            # # Iterate to gather the new candidate split idx
            # iter = True
            # candidate_split_idx = candidate_idxs[0] if len(candidate_idxs) > 0 else None
            # while iter and candidate_split_idx is not None:
            #     # Check if this split index results in valid segments, i.e., segments that comply with the min_segment_len criterium
            #     if np.abs(candidate_split_idx - 0) < self.min_segment_len or np.abs(len(self.t) - 1 - candidate_split_idx) < self.min_segment_len:  # NOTE: abs just to guarantee that we can use this function for both left and right segments
            #         candidate_idxs = candidate_idxs[1:]  # Remove the candidate split index that does not comply with the min_segment_len criterium and move to the next one
            #         candidate_split_idx = candidate_idxs[0] if len(candidate_idxs) > 0 else None
            #     else:
            #         iter = False     
            # # In case we have a valid point
            # if candidate_split_idx is not None:
            #     self.SPLIT_IDX.append(candidate_split_idx)
            #     self.LEAF.append(0)
            #     self.DIFFS.append(np.nan) # NOTE: for now, we are not using this
            #     # Removing impossible indexes
            #     self.vis_wya_thresholds_idx = [index for index in self.vis_wya_thresholds_idx if index != candidate_split_idx]
            #     self.vis_wya_thresholds_idx = [index for index in self.vis_wya_thresholds_idx if np.abs((candidate_split_idx - index)) >= self.min_segment_len and np.abs(((candidate_split_idx + self.min_segment_len) - index)) >= self.min_segment_len]
            # else:           
            #     self.SPLIT_IDX.append(np.nan)  
            #     self.LEAF.append(1)  
            #     self.DIFFS.append(np.nan)
            # logger.debug(f"Root node initialised with split index {candidate_split_idx} using Visvalingam-Wyatt criterium.")
            # return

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
        # self.xy_data = np.column_stack((self.t, self.y))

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

        # Order our indices according to the time indexes of the segments
        indices = np.array(self.CURRENT_INDICES)[leaf_idxs]
        seg_order = np.argsort(indices[:, 0])
        indices = indices[seg_order]
        leaf_idxs = np.array(leaf_idxs)[seg_order]
        prev_start_idx = 0

        for i, (start_end_idxs, leaf_idx) in enumerate(zip(indices, leaf_idxs)):
            # 1. DEFINE THE SEGMENT
            start, end = start_end_idxs
            if end != len(self.t) - 1:
                end = end + 3  # NOTE: Just to add some more points to the right of the segment, which will be useful for the fitting of the splines, as it will give us more information about the tendency of the signal in that segment. This is especially important for the last segments, which may have a very small number of points.
            t_seg = np.asarray(self.t[start:end + 1], dtype=float)
            u = t_seg - start
            y_seg = np.asarray(self.y[:, start:end + 1], dtype=float)

            # Empty variable initialisation for the coefficients
            splines = []

            # NOTE: For the initial spline, we have no restrictions regarding continuity and differentiability, so we can just use np.poly1d to fit the splines
            # 2. CREATE ALL POSSIBLE SPLINES
            if start == 0:
                for deg in range(max_degree + 1):
                    if deg == 0:
                        coeffs = np.mean(y_seg)
                    else:
                        poly_opt = PolyCreator(original_spline = None,
                                               target_idxs = (start, end),
                                               prev_start_idx = None,
                                               y_real = y_seg)
                        coeffs = poly_opt.optimize(poly_degree = deg, 
                                                   options = {'xatol': 1e-8, 'disp': False})
                    spline = np.poly1d(coeffs)
                    splines.append(spline)

            # Otherwise, we are going to proceed with the optimisation procedure, aligned with the optimisation constraints
            else:
                prev_start_idx = indices[i-1][0]
                prev_spline = self.SPLINES[leaf_idxs[i-1]] # Retrieve previous spline
                prev_f_t = prev_spline(int(start - prev_start_idx))
                prev_f_linha_t = prev_spline(int(start - prev_start_idx)) - prev_spline(int(start - prev_start_idx) - 1)
                # ou prev_f_linha_t = np.polyder(prev_spline)(start - prev_start_idx1)
                for deg in range(max_degree + 1):
                    # Degree 0 -> only makes sense if the previous was a constant function
                    if deg == 0:
                        prev_coeffs = prev_spline.c
                        if len(prev_coeffs) > 1:
                            continue
                        spline = np.poly1d(prev_coeffs)
                    # Degree 1 -> must keep the tendency from the previous function
                    elif deg == 1:
                        coeffs = [prev_f_linha_t, prev_f_t]
                        spline = np.poly1d(coeffs)
                    # Other degrees -> Use the optimisation class
                    else:
                        poly_opt = PolyCreator(original_spline = prev_spline,
                                               target_idxs = (start, end),
                                               prev_start_idx = prev_start_idx,
                                               y_real = y_seg)
                        coeffs = poly_opt.optimize(poly_degree = deg, options = {'xatol': 1e-8, 'disp': False})
                        spline = np.poly1d(coeffs)
                    
                    splines.append(spline)

            # 3. EVALUATE THE SPLINES
            result = []
            for spline in splines:
                score = self._spline_criterium(spline = spline, 
                                                spline_coeffs = spline.c, 
                                                target_indexes_splines = (int(u[0]), int(u[-1])), 
                                                target_indexes_real = (start, end + 1),
                                                perf_criterium = perf_criterium,
                                                comp_criterium = comp_criterium,
                                                comp_penalty_term = comp_penalty_term)
                result.append(score)
            
            # print(result)

            # Choosing the best results
            best_spline_idx = np.argmin(result)
            self.SPLINES[leaf_idx] = splines[best_spline_idx]
            self.DEGREE[leaf_idx] = len(splines[best_spline_idx].c) - 1

            # MSE calculation
            y_true = self.y[:, t_seg.astype(int)]
            y_pred = self.SPLINES[leaf_idx](u)
            self.MSE[leaf_idx] = np.mean((y_true - y_pred[None, :])**2)
    
            logger.debug(f"Best spline for segment {leaf_idx} (time indexes {self.CURRENT_INDICES[leaf_idx][0]}-{self.CURRENT_INDICES[leaf_idx][1]}) selected with degree {best_spline_idx} and score {result[best_spline_idx]}.")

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
            predictions[start:end + 1] = spline(np.arange(start-start, end-start+1))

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
        
        leaf_idxs = [idx for idx in range(len(self.LEAF)) if self.LEAF[idx] == 1]

        fig, ax = plt.subplots(figsize = (12, 4))
        # Original graph
        ax.plot(self.t, self.y, color = kwargs.get('orig_color', self.plots.palettes.blue_palette[6]), 
                alpha = kwargs.get('alpha', 1), 
                linewidth = kwargs.get('linewidth', 1), 
                # linestyle = '--', 
                label = 'Original')
        # Linear segments
        for leaf_idx in leaf_idxs:
            ax.plot(self.t[self.CURRENT_INDICES[leaf_idx][0]:self.CURRENT_INDICES[leaf_idx][1]+1], 
                    self._create_linear_spline(t_idx = self.CURRENT_INDICES[leaf_idx])(self.t[self.CURRENT_INDICES[leaf_idx][0]:self.CURRENT_INDICES[leaf_idx][1]+1]), 
                    color = kwargs.get('approx_color', self.plots.palettes.red_palette[5]), 
                    alpha = kwargs.get('alpha', 1), 
                    linewidth = kwargs.get('linewidth', 1),
                    label = 'Tree segments' if leaf_idx == leaf_idxs[0] else None)  # We only add the label for the first segment to avoid duplicate labels in the legend

        ax.legend()
        ax.set_xlabel('Time')
        ax.set_ylabel('Values')

        plt.show()



    
if __name__ == '__main__':

    # LOAD OUR DATA
    data = np.load('../data/CBF/class_0_group.npy')

    # DEFINE THE SPLIT POINTS
    spline_segmenter = SplineSegment(data)
    spline_segmenter.define_split_points(max_depth = 3, min_segment_len = 5, criterium = 'rdp', min_diff = 0.05)   # Criterium can be 'rdp' or 'vis-wya'

    # CREATE AND EVALUATE DIFFERENT DEGREES SPLINES
    spline_segmenter.create_splines(max_degree = 4, perf_criterium = 'mae', comp_criterium = 'lin_norm', comp_penalty_term = 0.05)
    preds = spline_segmenter.predict()

    # PLOTTING OUR FITTED SPLINES

    # Choosing the splines + time segments
    leaf_idx = [idx for idx in range(len(spline_segmenter.LEAF)) if spline_segmenter.LEAF[idx] == 1]
    splines_to_plot = [spline_segmenter.SPLINES[idx] for idx in leaf_idx]
    t_idx_to_plot = [spline_segmenter.CURRENT_INDICES[idx] for idx in leaf_idx]

    fig, ax = spline_segmenter.plots.plot_predictions(x = spline_segmenter.t,
                                                      y_pred = preds,
                                                      y_true = None,
                                                      split_points = spline_segmenter.SPLIT_IDX)
    for i, sample in enumerate(spline_segmenter.y):
        ax.plot(spline_segmenter.t, sample, color = spline_segmenter.plots.palettes.blue_palette[i % len(spline_segmenter.plots.palettes.blue_palette)], alpha = 0.3, linewidth = 1, label = 'Original' if i == 0 else None)
    
    plt.show()
    
    # plt.show()

    # print('END')