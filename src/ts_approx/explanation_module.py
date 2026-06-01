"""
    Series of methods that allow us to create the explanations for our framework (perhaps I'll create a class for this)
"""

import numpy as np
import pandas as pd
from collections import Counter
import tqdm
from typing import Optional, Tuple, Union
from scipy.spatial.distance import hamming, euclidean, minkowski
from kneeliverse.dfdt import knee, multi_knee
from kneeliverse import kneedle, dfdt, lmethod, menger
from sklearn.metrics import pairwise_distances

def _compute_distance(path1, 
                      path2, 
                      metric: str = 'hamming', 
                      ):
    """
        Auxiliary function that computes distances between two paths (it is used in grid format)
        Args:
            - path1 (np.ndarray): the path for the first sample, of shape (n_timesteps, )
            - path2 (np.ndarray): the path for the second sample, of shape (n_timesteps, )
            - metric (str): the distance metric to use. It currently supports ['euclidean', 'manhattan', 'hamming']. With hamming being focused on the grid-like distances
    """
    if metric == 'hamming':
        return hamming(path1, path2)
    elif metric == 'euclidean':
        return euclidean(path1, path2)
    elif metric == 'manhattan':
        return minkowski(path1, path2, p = 1)
    else:
        raise ValueError(f"Unsupported metric: {metric}")


# https://github.com/mariolpantunes/pyBlindOpt/blob/main/src/pyBlindOpt/utils.py
def _compute_crowding_distance(samples: np.ndarray) -> np.ndarray:
    """
    Crowding Distance Calculation (NSGA-II).

    Estimates the density of solutions surrounding a particular point in the objective space.
    Higher distance = More isolated (Better for diversity).

    Args:
        samples (np.ndarray): Shape (N, D)

    Returns:
        np.ndarray: Shape (N,). Higher value = More isolated (Better).
    """
    N, D = samples.shape
    if N == 0:
        return np.array([])

    distances = np.zeros(N)

    # We compute distance dimension by dimension
    for d in range(D):
        # 1. Sort by the current dimension
        # argsort gives us the indices that would sort the array
        sorted_indices = np.argsort(samples[:, d])
        sorted_samples = samples[sorted_indices, d]

        # 2. Handle Boundaries
        # The min and max points in each dim are always "infinite" distance (most isolated)
        distances[sorted_indices[0]] = np.inf
        distances[sorted_indices[-1]] = np.inf

        # 3. Compute Distance for Internal Points
        # Formula: (Next_Val - Prev_Val) / (Max_Val - Min_Val)
        scale = sorted_samples[-1] - sorted_samples[0]

        if scale == 0:
            continue  # All points are identical in this dimension

        # Vectorized difference: P[i+1] - P[i-1]
        # We slice sorted_samples from [2:] and [:-2] to get next/prev neighbors
        dim_dist = (sorted_samples[2:] - sorted_samples[:-2]) / scale

        # Add to the cumulative score of the corresponding original indices
        # Indices [1:-1] correspond to the internal points we just computed
        distances[sorted_indices[1:-1]] += dim_dist

    # Replace infinite values (boundaries) with the max finite value found
    # so probabilities don't break
    finite_mask = np.isfinite(distances)
    if np.any(finite_mask):
        max_dist = np.max(distances[finite_mask])
        distances[~finite_mask] = max_dist * 2.0
    else:
        # If all are infinite (e.g. N=2), fallback to ones
        distances[:] = 1.0

    return distances

def create_position_grid(bounds: Tuple[float, float],
                            y_grid: int = 10,
                            eps: float = 1e-6):
    """
        Based on our lower and upper bounds for the y variable, we will create some bins to discretize the space and create a grid-like representation of the paths.
        Args:
            - bounds (Tuple[float, float]): the lower and upper bounds for the y variable, which will be used to create the bins for the grid
            - y_grid (int): the number of bins to create for the grid. This will determine the granularity of our grid representation. A higher number of bins will create a finer grid, while a lower number of bins will create a coarser grid.
            - eps (float): small value just to ensure that the max value is included in the last cell
    """
    y_min, y_max = bounds
    y_bins = np.linspace(y_min - eps, y_max + eps, num = y_grid + 1)

    return y_bins

def assign_to_grid(samples: np.ndarray,
                   y_bins: np.ndarray):
    """
        Assigning the samples to the grid cells based on the created bins.
        Args:
            - samples (np.ndarray): array of shape (n_samples, n_time_steps) with the original feature values of the samples
            - y_bins (np.ndarray): array of shape (y_grid + 1, ) with the edges of the bins for the grid. This is the output of the create_position_grid function.
    """
    position_grid = np.digitize(samples, bins = y_bins) - 1   # -1 to convert from bin edges to cell indices
    return position_grid

def create_chain_code_encoding(samples: np.ndarray, deg: float = 30.):
    """
        Creating our encoding for the chain code representation of the samples.
        Args:
            - samples (np.ndarray): Shape (N, T) with N being the number of samples, and T the number of time steps.
            - deg (float): The degree threshold to determine the direction changes in the path. The lower the degree, the higher the encoding!
        Returns:
            - encoding (np.ndarray): Shape (N, T-1) with the chain code encoding of the paths based on the chosen angle
    """
    t = np.arange(samples.shape[1])
    t = np.repeat(t.reshape(1, -1), repeats = samples.shape[0], axis = 0)

    # Calculating the angle between consecutive segments of the path
    dt = np.diff(t, axis = 1)
    dy = np.diff(samples, axis = 1)
    angles = np.degrees(np.arctan2(dy, dt))

    # Create our chain encoding based on the angle changes
    angle_chain_code = np.arange(-90, 90 + deg, deg)
    encoding = np.digitize(angles, bins = angle_chain_code, right = False) - 1   # -1 makes it so that the first bin (-90 -> -90 + deg) is encoded as 0

    return encoding

def retrieve_path_probabilities(n_timesteps: int,
                                position_grid: np.ndarray,
                                y_grid: int = 10):
    """
        Retrievving the probabilities of each individual jump from a position y_t in time-step t to a position y_(t+1) in time-step t+1. If we have a grid of 10 cells, we will have a 10x10x(n_timesteps - 1) array with the probabilities of each jump.
        Args:
            - n_timesteps (int): number of time steps
            - position_grid (np.ndarray): array of shape (n_samples, n_time_steps) with the cell assignments for each sample and time-step
            - y_grid (int): number of cells in the grid for y-axis. IMPORTANT: this should be the same as the one used in the sample_discretization function, otherwise the cell assignments will not be correct.
        Returns:
            - initial_probs (np.ndarray): array of shape (y_grid, ) with the initial probabilities of being in each cell at time-step 0
            - prob_matrix (np.ndarray): array of shape (n_timesteps - 1, y_grid, y_grid) with the probabilities of jumping from each cell at time-step t to each cell at time-step t+1
    """

    # 1. Retrieve the initial probabilities 
    initial_probs = np.zeros(y_grid, dtype = float)
    initial_cell_positions = position_grid[:, 0]
    np.add.at(
        initial_probs,
        initial_cell_positions,
        1
    )
    initial_probs = initial_probs/np.sum(initial_probs)

    # 2. Transition probabilities
    prob_matrix = np.zeros(
        (n_timesteps - 1, y_grid, y_grid),
        dtype=float
    )
    for t in range(n_timesteps - 1):
        prev_cell_positions = position_grid[:, t]
        current_cell_positions = position_grid[:, t + 1]
        current_counts = np.zeros((y_grid, y_grid), dtype=float)
        np.add.at(
            current_counts,
            (prev_cell_positions, current_cell_positions),
            1
        )
        probabilities = current_counts/np.sum(current_counts)
        prob_matrix[t] = probabilities     

    return initial_probs, prob_matrix      

def top_k_viterbi_paths(initial_probs: np.ndarray,
                        transition_probs: np.ndarray,
                        eps: float = 1e-8,
                        k_final: int = 200,
                        k_per_state: Optional[int] = None,
                        prob_threshold: Optional[float] = None,
                        show_progress: bool = True):
    """
        Computing the top-k Viterbi paths using a per-state top-k dynamic programming approach through backpointers.
        Args:
            - initial_probs (np.ndarray): array of shape (y_grid, ) with the initial probabilities of being in each cell at time-step
            - transition_probs (np.ndarray): array of shape (n_timesteps - 1, y_grid, y_grid) with the probabilities of jumping from each cell at time-step t to each cell at time-step t+1
            - eps (float): Small value used only to avoid log underflow for positive probabilities. Zero probabilities remain impossible.
            - k_final (int): Number of top paths to retrieve at the end of the process. This is the main parameter that controls the number of paths we will get at the end.
            - k_per_state (Optional[int]): Number of partial paths to keep per state at each time step. If None, defaults to k_final.
            - prob_threshold (Optional[float]): Minimum probability threshold for considering a path. If None, no threshold is applied. This can speed up the process by ignoring very unlikely transitions.
            - show_progress (bool): Whether to display a progress bar during computation.
    """

    initial_probs = np.asarray(initial_probs, dtype=float)
    transition_probs = np.asarray(transition_probs, dtype=float)
    n_timesteps = transition_probs.shape[0] + 1
    n_states = initial_probs.shape[0]

    # Small verifications
    if initial_probs.ndim != 1:
        raise ValueError("initial_probs must have shape (n_states,).")
    if transition_probs.ndim != 3:
        raise ValueError(
            "transition_probs must have shape "
            "(n_timesteps - 1, n_states, n_states)."
        )
    if transition_probs.shape[1] != n_states or transition_probs.shape[2] != n_states:
        raise ValueError(
            "transition_probs must have shape "
            "(n_timesteps - 1, n_states, n_states), where n_states matches "
            "initial_probs.shape[0]."
        )
    if k_per_state is None:
        k_per_state = k_final

    #####################################
    # Logarithm of the probabilities
    #####################################
    log_initial = np.full(n_states, -np.inf, dtype=float)
    valid_initial = initial_probs > 0   # NOTE: We automatically filter out impossible paths
    log_initial[valid_initial] = np.log(
        np.maximum(initial_probs[valid_initial], eps)
    )

    #####################################
    # Convert transition probs to log-space
    #####################################
    valid_transitions = transition_probs > 0 if prob_threshold is None else transition_probs > prob_threshold
    log_transitions = np.full_like(transition_probs, -np.inf, dtype=float)
    log_transitions[valid_transitions] = np.log(
        np.maximum(transition_probs[valid_transitions], eps)
    )

    #####################################
    # Auxiliar scoring variables
    #####################################  
    # scores[t, state, rank] stores the log-prob of the rank-th best partial path ending in 'state' at time 't'
    # back_state[t, state, rank] and back_rank[t, state, rank] provide the previous state for path ending at 'state' with rank 'rank' at 't+1', and the previous rank at time 't'
    scores = np.full(
        (n_timesteps, n_states, k_per_state),
        -np.inf,
        dtype=float,
    )
    back_state = np.full(
        (n_timesteps - 1, n_states, k_per_state),
        -1,
        dtype=int,
    )
    back_rank = np.full(
        (n_timesteps - 1, n_states, k_per_state),
        -1,
        dtype=int,
    )

    # Initialisation for t = 0
    scores[0, :, 0] = log_initial

    iterator = range(n_timesteps - 1)
    if show_progress:
        iterator = tqdm.tqdm(iterator, desc = 'Time-steps')


    #####################################
    # Main recursive loop
    #####################################     

    for t in iterator:

        prev_scores = scores[t]

        for next_state in tqdm.tqdm(range(n_states), desc = 'Next States', leave = False):

            # Candidate scores
            candidate_scores = (prev_scores + log_transitions[t, :, next_state][:, None])
            flat_scores = candidate_scores.ravel()
            finite_mask = np.isfinite(flat_scores)
            # In case no score is valid...
            if not np.any(finite_mask):
                continue
            
            # Compute the valid scores
            valid_flat_indices = np.where(finite_mask)[0]
            valid_scores = flat_scores[valid_flat_indices]            
            n_keep = min(k_per_state, len(valid_scores))

            # Get top n_keep candidates without sorting all candidates.
            if len(valid_scores) > n_keep:
                top_local_indices = np.argpartition(
                    valid_scores,
                    -n_keep,
                )[-n_keep:]
            else:
                top_local_indices = np.arange(len(valid_scores))            

            # Sort only the selected candidates.
            top_local_indices = top_local_indices[
                np.argsort(valid_scores[top_local_indices])[::-1]
            ]

            top_flat_indices = valid_flat_indices[top_local_indices]
            top_scores = flat_scores[top_flat_indices]

            previous_states = top_flat_indices // k_per_state
            previous_ranks = top_flat_indices % k_per_state

            scores[t + 1, next_state, :n_keep] = top_scores
            back_state[t, next_state, :n_keep] = previous_states
            back_rank[t, next_state, :n_keep] = previous_ranks

    #####################################
    # Final global top-k selection across all ending states and ranks.
    #####################################
    final_scores_flat = scores[-1].ravel()
    finite_mask = np.isfinite(final_scores_flat)

    if not np.any(finite_mask):
        empty_paths = np.empty((0, n_timesteps), dtype=int)
        empty_log_probs = np.empty((0,), dtype=float)
        empty_probs = np.empty((0,), dtype=float)

        return empty_paths, empty_log_probs, empty_probs

    valid_final_indices = np.where(finite_mask)[0]
    valid_final_scores = final_scores_flat[valid_final_indices]

    n_returned = min(k_final, len(valid_final_scores))

    # Select only the top n_returned candidates without sorting all candidates.
    if len(valid_final_scores) > n_returned:
        top_final_local_indices = np.argpartition(
            valid_final_scores,
            -n_returned,
        )[-n_returned:]
    else:
        top_final_local_indices = np.arange(len(valid_final_scores))

    top_final_local_indices = top_final_local_indices[
        np.argsort(valid_final_scores[top_final_local_indices])[::-1]
    ]

    top_final_flat_indices = valid_final_indices[top_final_local_indices]
    log_probs = final_scores_flat[top_final_flat_indices]

    final_states = top_final_flat_indices // k_per_state
    final_ranks = top_final_flat_indices % k_per_state

    #####################################
    # Reconstruct paths using backpointers.
    #####################################
    paths = np.zeros((n_returned, n_timesteps), dtype=int)

    for path_idx in range(n_returned):
        state = final_states[path_idx]
        rank = final_ranks[path_idx]

        for t in range(n_timesteps - 1, -1, -1):
            paths[path_idx, t] = state

            if t > 0:
                previous_state = back_state[t - 1, state, rank]
                previous_rank = back_rank[t - 1, state, rank]

                if previous_state < 0 or previous_rank < 0:
                    raise RuntimeError(
                        "Invalid backpointer encountered during path "
                        "reconstruction. This usually indicates that a path "
                        "with -inf probability was selected unexpectedly."
                    )

                state = previous_state
                rank = previous_rank

    probs = np.exp(log_probs)

    return paths, log_probs, probs


def select_n_diverse_paths_new(paths: np.ndarray,
                               probs: np.ndarray,
                               w_dist: float = 0.5,
                               metric: str = 'hamming',
                               eps: float = 1e-6,
                               N: int = None):
    """
        New function to select the most diverse paths. Instead of using crowding distances, it uses pairwise distances
    """

    # Pairwise distances
    dist_matrix = pairwise_distances(paths, metric = metric)
    dist_matrix = dist_matrix / (dist_matrix.max() + eps)
    diversity_score = np.mean(dist_matrix, axis = 1)

    # normalised probs
    norm_probs = (probs - np.min(probs))/(np.max(probs) - np.min(probs) + eps)

    # final score
    score = w_dist*diversity_score + (1-w_dist)*norm_probs
    ordered_indices = np.argsort(score)[::-1]
    ordered_scores = score[ordered_indices]
    if N is not None:
        selected_paths = paths[ordered_indices][:N]
        return selected_paths

    # otherwise, we use a knee detection algorithm to find the optimal number of paths
    x = np.arange(len(ordered_scores))
    ranks = x.reshape(-1, 1)
    ranks = np.hstack((ranks, ordered_scores.reshape(-1, 1)))
    try:
        knee = lmethod.knee(points = ranks)
        if knee is None:
            knee = 2
    except:
        knee = 2

    return knee


def select_n_diverse_paths(paths: np.ndarray,
                           probs: np.ndarray,
                           w_dist: float = 0.5,
                           N: int = None,
                           r_threshold: float = 0.1):
    """
        After defining the best paths, this function should be used to select the N most diverse ones based on a mix of a distance metric with their probabilities, both normalised!
        Args:
            - paths (np.ndarray): array with all the paths, of shape (n_paths, n_timesteps)
            - probs (np.ndarray): array with the probabilities of each path, of shape (n_paths, )
            - w_dist (float): weight to be applied to the distance metric in the final score for selecting the paths. The final score will be a mix of the distance to the already selected paths and the probability of the path, both normalised. A higher w_dist will give more importance to the distance metric, while a lower w_dist will give more importance to the probabilities.
            - N (int): Number of diverse paths to select
            - r_threshold (float): Threshold for the knee defining radius
    """
    dists = _compute_crowding_distance(paths)
    # normalised distances + probs
    norm_top_probs = (probs - np.min(probs))/(np.max(probs) - np.min(probs))
    norm_distances = (dists - np.min(dists))/(np.max(dists) - np.min(dists))
    # final score
    score = w_dist*norm_distances + (1 - w_dist)*norm_top_probs
    ordered_indices = np.argsort(score)[::-1]
    ordered_scores = score[ordered_indices]
    if N is not None:
        selected_paths = paths[ordered_indices][:N]
        return selected_paths

    # otherwise, we use a knee detection algorithm to find the optimal number of paths
    x = np.arange(len(ordered_scores))
    ranks = x.reshape(-1, 1)
    ranks = np.hstack((ranks, ordered_scores.reshape(-1, 1)))
    try:
        knee = lmethod.knee(points = ranks)
        if knee is None:
            knee = 2
    except:
        knee = 2

    # # NOTE: different approach
    # diff = []
    # for idx in range(len(ranks) - 1):
    #     if idx == 0 or idx == 200:
    #         continue
    #     diff.append((ranks[idx-1, 1] - ranks[idx, 1]) - (ranks[idx, 1] - ranks[idx+1, 1]))
    # a = np.argsort(diff)[::-1]
    # knee = a[0] + 1
    # selected_paths = paths[ordered_indices][:knee+1]

    # # I only want to select points where the concativity is clockwise, meaning that we only have points where we have a significant decrease before a smaller decrease, and not the opposite
    # valid_idxs = [i for i, conc in enumerate(concs) if conc.value == 'counter-clockwise']
    # knees, concs = knees[valid_idxs], concs[valid_idxs]

    # # Radius verification
    # valid_knees = []
    # for knee_idx in knees:
    #     radius = _get_circum_radius(ranks, knee_idx)
    #     if radius < r_threshold:
    #         valid_knees.append(knee_idx)
    
    # knees = kneedle.knees(points = ranks, sensitivity = 1, t = 0.05)
    # selected_paths = paths[ordered_indices][:valid_knees[0]+1] if len(valid_knees) > 0 else paths[ordered_indices][:knees[0]+1]
    
    selected_paths = paths[ordered_indices][:knee+1]

    return selected_paths

def sample_grouping(base_paths: np.ndarray,
                    base_chain_codes: np.ndarray,
                    sample_paths: np.ndarray,
                    sample_chain_codes: np.ndarray,
                    metric: str = 'euclidean',
                    w_path_dist: float = 0.5,
                    return_distances: bool = False):
    """
        Dedicated to grouping the samples based on their closest base path.
        Args:
            - base_paths (np.ndarray): array with the base paths, of shape (n_base_paths, n_timesteps)
            - base_chain_codes (np.ndarray): array with the chain code encodings of the base paths, of shape (n_base_paths, n_timesteps - 1)
            - sample_paths (np.ndarray): array with the paths of the samples, of shape (n_samples, n_timesteps)
            - sample_chain_codes (np.ndarray): array with the chain code encodings of the sample paths, of shape (n_samples, n_timesteps - 1)
            - metric (str): distance metric to use for the distance between the paths. Can be 'euclidean', 'manhattan', 'hamming'
            - w_path_dist (float): weight to be applied to the distance between the paths in the final distance metric for grouping the samples. The final distance will be a mix of the distance between the paths and the distance between their chain code encodings, both normalised. A higher w_path_dist will give more importance to the distance between the paths, while a lower w_path_dist will give more importance to the distance between their chain code encodings.
            - return_distances (bool): whether to return the computed distances along with the assigned groups. Is mainly used in optimisation
    """
    if len(sample_paths) != len(sample_chain_codes):
        raise ValueError("sample_paths and sample_chain_codes must have the same number of samples.")
    if len(base_paths) != len(base_chain_codes):
        raise ValueError("base_paths and base_chain_codes must have the same number of samples.")
    if len(sample_paths) == 0:
        raise ValueError("sample_paths cannot be empty.")

    n_samples, n_base_paths = sample_paths.shape[0], base_paths.shape[0]
    # Compute distances between paths and chain code encodings
    dists, chain_dists = np.zeros((n_samples, n_base_paths)), np.zeros((n_samples, n_base_paths))
    for i, path in enumerate(sample_paths):
        dists[i] = np.array([_compute_distance(path, base_path, metric) for base_path in base_paths])
        chain_dists[i] = np.array([_compute_distance(sample_chain_codes[i], base_chain_codes[j], metric) for j in range(n_base_paths)])
    # Normalise distances
    norm_dists = (dists - np.min(dists, axis = 0))/(np.max(dists, axis = 0) - np.min(dists, axis = 0) + 1e-8)
    norm_chain_dists = (chain_dists - np.min(chain_dists, axis = 0))/(np.max(chain_dists, axis = 0) - np.min(chain_dists, axis = 0) + 1e-8)
    # Final distance for grouping
    final_dists = w_path_dist*norm_dists + (1-w_path_dist)*norm_chain_dists
    # Assign each sample to the closest base path group
    assigned_groups = np.argmin(final_dists, axis = 1)

    if return_distances:
        return assigned_groups, final_dists, dists, chain_dists
    
    return assigned_groups, final_dists

def correct_groups(groups: np.ndarray,
                     n_base_paths: int,
                     distances: np.ndarray,
                     min_samples_per_group: Union[int, float] = 5):
    """
        Auxiliary function, only to be used when CREATING THE BASE GROUPS, to ensure that we have a minimum number of samples per group. If we have groups that do not satisfy the minimum number of samples, they will be returned to their 2nd closest group, a process that is repeated until all groups satisfy the minimum number of samples. 
        Args:
            - groups (np.ndarray): array with the assigned group for each sample, of shape (n_samples, )
            - n_base_paths (int): number of base paths
            - distances (np.ndarray): array with the distances of each sample to each base path, of shape (n_samples, n_base_paths). This is used to find the 2nd closest group for the samples in the groups that do not satisfy the minimum number of samples criterium.
            - min_samples_per_group (Union[int, float]): minimum number of samples required per group. If int, it will be the absolute number of samples required. If float, it will be the percentage of samples required per group.
    """

    if isinstance(min_samples_per_group, float):
        min_samples_per_group = int(min_samples_per_group * len(groups))

    # Create a group count, based on the number of base paths (we may have base paths with no assigned paths)
    group_counts = np.bincount(groups, minlength = n_base_paths)
    
    # Group verification -- if ALL groups have more than min_samples_per_group samples
    if np.all(group_counts > min_samples_per_group):
        return groups
    
    # Otherwise, we need to remove groups that do not satisfy the minimum number of samples criterium
    removed_mask = np.zeros(len(group_counts), dtype = bool)   # Placeholder for the groups that we will remove in the merging process

    while True:
        
        active_group_mask = (~removed_mask) & (group_counts > 0)
        # Stopage criterium 1 - if we only have one remaining group
        if np.sum(active_group_mask) <= 1:
            break
        # Stoppage criterium 2 - if all groups satistfy the minimum size
        if np.all(group_counts[active_group_mask] >= min_samples_per_group):
            break      

        # Find the group with the minimum number of samples
        masked_sizes = group_counts.copy().astype(float)
        masked_sizes[~active_group_mask] = np.inf
        min_group_idx = np.argmin(masked_sizes)
        min_group_sample_indexes = np.where(groups == min_group_idx)[0]
        # Retrieve the second closest group for the samples in the minimum group
        aux_dists = distances[min_group_sample_indexes]
        aux_dists[:, ~active_group_mask] = np.inf
        aux_dists[:, min_group_idx] = np.inf # NOTE: these two operations are just to ensure that we are only comparing the distances to the active groups
        # Get closest valid group
        new_group_idx = np.argmin(aux_dists, axis = 1)
        # Re-assign the samples in the minimum group to their second closest group
        groups[min_group_sample_indexes] = new_group_idx
        # Update the group counts
        group_counts = np.bincount(groups, minlength = n_base_paths)
        removed_mask[min_group_idx] = True

    return groups




### Auxiliary methods to choose the best knee point!!!

def _get_circum_radius(points, current_idx, eps = 1e-12):
    """
        Auxiliary method that allows us to compute the circumradius of a triangle formed by three points, which is used in the multi-knee detection algorithm to find the knee points. The circumradius is a measure of how "curved" the triangle is, and it is used to determine if a point is a knee point based on its curvature. The lower the radius, the more likely it is that the point is a knee point.
        Args:   
            - points (np.ndarray): array of shape (n_points, 2) with the points of the curve, where the first column is the x values and the second column is the y values
            - current_idx (int): index of the current point for which we want to compute the circumradius
    """

    prev_point = points[current_idx - 1]
    current_point = points[current_idx]
    next_point = points[current_idx + 1]

    # Compute the lengths of the sides of the triangle formed by the three points
    a = np.linalg.norm(current_point - prev_point)
    b = np.linalg.norm(next_point - current_point)
    c = np.linalg.norm(next_point - prev_point)

    # Compute the area of the triangle
    cross = np.cross(current_point - prev_point, next_point - prev_point)
    area = 0.5 * np.abs(cross)

    if area < eps:
        return np.inf
    
    radius = (a*b*c)/(4*area)

    return radius


def knee_radius(points, knee_idx):
    """
        Computes local circumradius around a candidate knee.
    """

    if knee_idx <= 0 or knee_idx >= len(points) - 1:
        return np.inf

    return _get_circum_radius(
        points,
        knee_idx
    )