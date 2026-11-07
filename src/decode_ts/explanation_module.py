"""
    Series of methods that allow us to create the explanations for our framework (perhaps I'll create a class for this)
"""

import os
import numba as nb
import numpy as np
import pandas as pd
from collections import Counter
import tqdm
from typing import Tuple, Union
from scipy.spatial.distance import hamming, euclidean, minkowski
from kneeliverse.dfdt import knee, multi_knee
from kneeliverse import kneedle, dfdt, lmethod, menger
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import KNeighborsClassifier as KNN
from munch import Munch
from typing import Union
from decode_ts.utils import load_explanation_hyperparams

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


def identify_boundary_samples(encoded_X, labels, knn_kwargs = None, min_proportion = 0.25, knn_model = None, batch_size: int = 2000):

    """
        Method to identify the boundary samples in the encoded synthetic dataset through KNN.
        Args:
            - encoded_X (np.ndarray): encoded training features matrix, of shape (n_samples, n_features)
            - encoded_Y (np.ndarray): encoded training labels vector, of shape (n_samples, )
            - knn_kwargs (dict): dictionary of keyword arguments to be passed to the KNN model
            - min_proportion (float): minimum proportion of neighbours that should belong to a different class for a sample to be considered a boundary sample
            - knn_model: a pre-fitted KNN model (optional)
            - batch_size (int): batch size for processing the samples in batches to avoid memory issues
        Returns:
            - boundary_samples_idx (np.ndarray): indices of the boundary samples in the encoded dataset
            - remaining_samples_idx (np.ndarray): indices of the remaining samples in the encoded dataset
            - dataset_info (dict): dictionary containing information about the distribution of classes in the neighbourhood of each sample. The keys are tuples with the class combinations, and the values are dictionaries with the count of samples for each combination and their corresponding indexes in the dataset
    """

    # Initialize or reuse KNN
    if knn_model is not None:
        knn = knn_model
    else:
        if knn_kwargs is None:
            knn_kwargs = dict(n_neighbors=5, metric='euclidean')

        knn = KNN(**knn_kwargs)
        knn.fit(encoded_X, labels)

    n_samples = len(encoded_X)
    classes_per_row = []
    dataset_info = dict()

    # Process samples in batches to avoid memory issues
    for start in range(0, n_samples, batch_size):

        end = min(start + batch_size, n_samples)
        probs = knn.predict_proba(encoded_X[start:end])
        for local_idx, row in enumerate(probs):
            idx = start + local_idx
            class_combo = tuple(
                knn.classes_[np.where(row >= min_proportion)[0]]
            )
            classes_per_row.append(class_combo)
            if class_combo not in dataset_info:
                dataset_info[class_combo] = {
                    "count": 0,
                    "indexes": []
                }
            dataset_info[class_combo]["count"] += 1
            dataset_info[class_combo]["indexes"].append(idx)

    boundary_mask = np.array([len(classes) >= 2 for classes in classes_per_row])

    boundary_samples_idx = np.flatnonzero(boundary_mask)
    remaining_samples_idx = np.flatnonzero(~boundary_mask)

    return boundary_samples_idx, remaining_samples_idx, dataset_info, knn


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
    return position_grid.astype(np.int8, copy = False)

def create_chain_code_encoding(samples: np.ndarray, deg: float = 30.):
    """
        Creating our encoding for the chain code representation of the samples.
        Args:
            - samples (np.ndarray): Shape (N, T) with N being the number of samples, and T the number of time steps.
            - deg (float): The degree threshold to determine the direction changes in the path. The lower the degree, the higher the encoding!
        Returns:
            - encoding (np.ndarray): Shape (N, T-1) with the chain code encoding of the paths based on the chosen angle
    """
    # NOTE: we are assuming that dt is always 1, to reduce computation burdens
    # t = np.arange(samples.shape[1])
    # t = np.repeat(t.reshape(1, -1), repeats=samples.shape[0], axis=0)

    # dt = np.diff(t, axis=1)
    dy = np.diff(samples, axis=1)
    # angles = np.degrees(np.arctan2(dy, dt))
    angles = np.degrees(np.arctan2(dy, 1.0))  

    # Bin boundaries centred around 0 degrees
    bins = np.arange(-90 + deg / 2, 90, deg)

    encoding = np.digitize(angles, bins=bins)

    return encoding.astype(np.int8, copy = False)

def retrieve_path_probabilities(n_timesteps: int,
                                position_grid: np.ndarray,
                                y_grid: int = 10,
                                alpha: float = 0.1):
    """
        Retrievving the probabilities of each individual jump from a position y_t in time-step t to a position y_(t+1) in time-step t+1. If we have a grid of 10 cells, we will have a 10x10x(n_timesteps - 1) array with the probabilities of each jump.
        Args:
            - n_timesteps (int): number of time steps
            - position_grid (np.ndarray): array of shape (n_samples, n_time_steps) with the cell assignments for each sample and time-step
            - y_grid (int): number of cells in the grid for y-axis. IMPORTANT: this should be the same as the one used in the sample_discretization function, otherwise the cell assignments will not be correct.
            - alpha (float): smoothing parameter to avoid zero probabilities.
        Returns:
            - initial_probs (np.ndarray): array of shape (y_grid, ) with the initial probabilities of being in each cell at time-step 0
            - prob_matrix (np.ndarray): array of shape (n_timesteps - 1, y_grid, y_grid) with the probabilities of jumping from each cell at time-step t to each cell at time-step t+1
    """

    # Initial probabilities (smoothed)
    initial_probs = np.zeros(y_grid, dtype=float)
    np.add.at(initial_probs, position_grid[:, 0], 1)
    initial_probs = (initial_probs + alpha) / (initial_probs.sum() + alpha * y_grid)

    # Transition probabilities (smoothed, row-wise)
    prob_matrix = np.zeros((n_timesteps - 1, y_grid, y_grid), dtype=float)
    for t in range(n_timesteps - 1):
        current_counts = np.zeros((y_grid, y_grid), dtype=float)
        np.add.at(
            current_counts,
            (position_grid[:, t], position_grid[:, t + 1]),
            1,
        )
        smoothed = current_counts + alpha
        row_sums = smoothed.sum(axis=1, keepdims=True)
        prob_matrix[t] = smoothed / row_sums

    return initial_probs, prob_matrix  

# ---------------- retrieve_path_probabilities numba version ---------------- #
@nb.njit(cache=True)
def _transition_counts(grid, y_grid):
    n, T = grid.shape
    init = np.zeros(y_grid)
    cnt = np.zeros((T - 1, y_grid, y_grid))
    for i in range(n):
        init[grid[i, 0]] += 1
        for t in range(T - 1):
            cnt[t, grid[i, t], grid[i, t + 1]] += 1
    return init, cnt


def retrieve_path_probabilities_nb(n_timesteps, position_grid, y_grid=10, alpha=0.1):
    init, cnt = _transition_counts(position_grid, y_grid)
    init = (init + alpha) / (init.sum() + alpha * y_grid)
    sm = cnt + alpha
    return init, sm / sm.sum(2, keepdims=True)

###############################################################################

def diverse_viterbi_paths(initial_probs: np.ndarray,
                          transition_probs: np.ndarray,
                          n_paths: int,
                          penalty: float = 2.0,
                          eps: float = 1e-8,
                          show_progress: bool = True):
    """
        Iteratively find diverse high-probability paths. After each Viterbi run,
        we penalise transitions used by the found path in the log-transition
        matrix, so the next run is forced into a different region of path-space.

        Args:
            - initial_probs: Initial state probabilities.
            - transition_probs: Transition probabilities.
            - n_paths: Number of diverse paths to find.
            - penalty: how much log-probability to subtract per used transition.
                     Larger = more aggressive diversity.
            - eps: Small value to avoid taking log of zero.
            - show_progress: Whether to show a progress bar.
    """

    log_initial = np.log(np.maximum(initial_probs, eps))
    log_trans = np.log(np.maximum(transition_probs, eps))
    # mask of structurally impossible transitions (kept at -inf)
    impossible = transition_probs <= 0
    log_trans[impossible] = -np.inf

    T = transition_probs.shape[0] + 1
    S = initial_probs.shape[0]
    log_initial_work = log_initial.copy()
    log_trans_work = log_trans.copy()

    found_paths = []
    found_log_probs = []

    iterator = range(n_paths)
    if show_progress:
        iterator = tqdm.tqdm(iterator, desc='Diverse paths')

    for _ in iterator:
        # Standard single-best Viterbi on the (possibly penalised) model
        scores = np.full((T, S), -np.inf)
        backptr = np.full((T - 1, S), -1, dtype=int)
        scores[0] = log_initial_work

        for t in range(T - 1):
            # cand[i, j] = score of being at i at time t, then going to j
            cand = scores[t][:, None] + log_trans_work[t]
            backptr[t] = np.argmax(cand, axis=0)
            scores[t + 1] = cand[backptr[t], np.arange(S)]

        # No reachable end state => stop early
        if not np.isfinite(scores[-1]).any():
            break

        end_state = int(np.argmax(scores[-1]))
        log_p = float(scores[-1, end_state])

        # Reconstruct
        path = np.zeros(T, dtype=int)
        path[-1] = end_state
        for t in range(T - 2, -1, -1):
            path[t] = backptr[t, path[t + 1]]

        # Score against ORIGINAL (unpenalised) model for honest log-prob
        original_log_p = log_initial[path[0]] + sum(
            log_trans[t, path[t], path[t + 1]] for t in range(T - 1)
        )

        found_paths.append(path)
        found_log_probs.append(original_log_p)

        # Penalise transitions used by this path (in the WORKING copy only)
        log_initial_work[path[0]] -= penalty
        for t in range(T - 1):
            log_trans_work[t, path[t], path[t + 1]] -= penalty

    return np.array(found_paths), np.array(found_log_probs)

# ---------------- diverse_viterbi_paths numba version---------------- #
@nb.njit(cache=True)
def _viterbi(log_init, log_trans):
    Tm1, S, _ = log_trans.shape
    scores = log_init.copy()
    back = np.empty((Tm1, S), dtype=np.int64)
    for t in range(Tm1):
        new = np.full(S, -np.inf)
        for j in range(S):
            for i in range(S):
                v = scores[i] + log_trans[t, i, j]
                if v > new[j]:
                    new[j] = v
                    back[t, j] = i
        scores = new
    end = np.argmax(scores)
    path = np.empty(Tm1 + 1, dtype=np.int64)
    path[-1] = end
    for t in range(Tm1 - 1, -1, -1):
        path[t] = back[t, path[t + 1]]
    return path, scores[end]


@nb.njit(cache=True)
def diverse_viterbi_paths_nb(initial_probs, transition_probs, n_paths, penalty, eps = 1e-8):
    log_i = np.log(np.maximum(initial_probs, eps)); log_t = np.log(np.maximum(transition_probs, eps))
    Tm1 = log_t.shape[0]
    li, lt = log_i.copy(), log_t.copy()
    paths = np.empty((n_paths, Tm1 + 1), dtype=np.int64)
    lps = np.empty(n_paths)
    k = 0
    for _ in range(n_paths):
        path, s = _viterbi(li, lt)
        if not np.isfinite(s):
            break
        lp = log_i[path[0]]
        for t in range(Tm1):
            lp += log_t[t, path[t], path[t + 1]]
        paths[k], lps[k] = path, lp
        k += 1
        li[path[0]] -= penalty
        for t in range(Tm1):
            lt[t, path[t], path[t + 1]] -= penalty
    return paths[:k], lps[:k]
##########################################################################

def select_n_diverse_paths_greedy(paths: np.ndarray,
                                  log_probs: np.ndarray,
                                  w_dist: float = 0.5,
                                  metric: str = 'hamming',
                                  N: int = None,
                                  eps: float = 1e-6,
                                  **knee_kwargs):
    """
        Greedy farthest-point selection blended with path log-probability.
        Diversity is measured against the ALREADY-SELECTED set, not the full pool,
        which is what actually produces a spread-out archetype set.
        Args:
            - paths: array of shape (n_paths, n_timesteps) with the paths to select from
            - log_probs: array of shape (n_paths, ) with the log-probabilities of each path
            - w_dist: weight to apply to the distance term in the selection score. Higher means more emphasis on diversity, lower means more emphasis on log-probability.
            - metric: distance metric to use for the distance between the paths. Can be 'euclidean', 'manhattan', 'hamming'
            - N: number of paths to select. If None, the method will automatically determine the optimal number of paths based on the knee point in the score trace.
            - **knee_kwargs: additional keyword arguments for knee point detection.
    """

    n_paths = paths.shape[0]
    dist_matrix = pairwise_distances(paths, metric = metric)
    dist_matrix = dist_matrix / (dist_matrix.max() + eps)

    norm_logp = (log_probs - log_probs.min()) / (log_probs.max() - log_probs.min() + eps)

    # Seed: highest log-prob path
    selected = [int(np.argmax(norm_logp))]
    remaining = set(range(n_paths)) - set(selected)

    # Track each remaining path's min distance to the selected set
    min_dist_to_selected = dist_matrix[selected[0]].copy()

    scores_trace = [w_dist * 0.0 + (1 - w_dist) * norm_logp[selected[0]]]

    target = N if N is not None else n_paths  # generate full ranking, knee-cut later

    while len(selected) < target and remaining:
        candidates = np.array(sorted(remaining))
        div_term = min_dist_to_selected[candidates]
        prob_term = norm_logp[candidates]
        score = w_dist * div_term + (1 - w_dist) * prob_term

        best_local = np.argmax(score)
        best_idx = int(candidates[best_local])

        selected.append(best_idx)
        scores_trace.append(float(score[best_local]))
        remaining.remove(best_idx)

        # Update min-distance-to-selected for the rest
        min_dist_to_selected = np.minimum(min_dist_to_selected, dist_matrix[best_idx])

    if N is not None:
        selected_indices = np.asarray(selected, dtype = int)

    else:
        # Knee on the score trace to auto-pick N
        scores_arr = np.array(scores_trace)
        ranks = np.column_stack([np.arange(len(scores_arr)), scores_arr])
        try:
            k = lmethod.knee(points = ranks[1:], **knee_kwargs) + 2  # skip the first point (always selected, zero diversity)
            if k is None:
                k = 1   # Just to ensure we have at least 1 archetypes, otherwise we might end up with a very small set of archetypes that are not very useful for the explanations
        except Exception:
            k = 1

        k = max(1, min(k, 5, len(selected)))
        selected_indices = np.asarray(selected[:k], dtype=int)

    selected_paths = paths[selected_indices]
    selected_log_probs = log_probs[selected_indices]

    return selected_paths, selected_log_probs, selected_indices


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
    norm_dists = (dists - np.min(dists, axis = 1, keepdims = True))/(np.max(dists, axis = 1, keepdims = True) - np.min(dists, axis = 1, keepdims = True) + 1e-8)
    norm_chain_dists = (chain_dists - np.min(chain_dists, axis = 1, keepdims = True))/(np.max(chain_dists, axis = 1, keepdims = True) - np.min(chain_dists, axis = 1, keepdims = True) + 1e-8)
    # Final distance for grouping
    final_dists = w_path_dist*norm_dists + (1-w_path_dist)*norm_chain_dists
    # Assign each sample to the closest base path group
    assigned_groups = np.argmin(final_dists, axis = 1)

    if return_distances:
        return assigned_groups, final_dists, dists, chain_dists
    
    return assigned_groups, final_dists

# ---------------- sample_grouping numba version ---------------- #
@nb.njit(parallel=True, cache=True, fastmath=True)
def _pair_dists(samples, bases, metric):  # metric: 0 euclid, 1 manhattan, 2 hamming
    n, T = samples.shape
    k = bases.shape[0]
    out = np.empty((n, k))
    for i in nb.prange(n):
        for j in range(k):
            acc = 0.0
            for t in range(T):
                d = float(samples[i, t]) - float(bases[j, t])
                if metric == 0:
                    acc += d * d
                elif metric == 1:
                    acc += abs(d)
                else:
                    acc += d != 0.0
            out[i, j] = np.sqrt(acc) if metric == 0 else (acc / T if metric == 2 else acc)
    return out


def sample_grouping_nb(base_paths, base_chain_codes, sample_paths, sample_chain_codes, metric='euclidean', w_path_dist=0.5, return_distances = False):
    """
        Sample grouping function using numba for performance
    """
    m = {'euclidean': 0, 'manhattan': 1, 'hamming': 2}[metric]
    d = _pair_dists(sample_paths, base_paths, m)
    c = _pair_dists(sample_chain_codes, base_chain_codes, m)
    nd = (d - d.min(1, keepdims=True)) / (d.max(1, keepdims=True) - d.min(1, keepdims=True) + 1e-8)
    nc = (c - c.min(1, keepdims=True)) / (c.max(1, keepdims=True) - c.min(1, keepdims=True) + 1e-8)
    f = w_path_dist * nd + (1 - w_path_dist) * nc
    if return_distances:
        return np.argmin(f, 1), f, d, c
    return np.argmin(f, 1), f

##################################################################


def correct_groups(groups: np.ndarray,
                     n_base_paths: int,
                     distances: np.ndarray,
                     min_samples_per_group: int = Union[int, float]):
    """
        Auxiliary function, only to be used when CREATING THE BASE GROUPS, to ensure that we have a minimum number of samples per group. If we have groups that do not satisfy the minimum number of samples, they will be returned to their 2nd closest group, a process that is repeated until all groups satisfy the minimum number of samples. 
        Args:
            - groups (np.ndarray): array with the assigned group for each sample, of shape (n_samples, )
            - n_base_paths (int): number of base paths
            - distances (np.ndarray): array with the distances of each sample to each base path, of shape (n_samples, n_base_paths). This is used to find the 2nd closest group for the samples in the groups that do not satisfy the minimum number of samples criterium.
            - min_samples_per_group (int): minimum number of samples required per group (it can be a percentage)
    """

    if min_samples_per_group is None:
        raise ValueError("min_samples_per_group must be provided, as it is used to ensure that we have a minimum number of samples per group.")
    else:
        if isinstance(min_samples_per_group, float):
            min_samples_per_group = max(int(min_samples_per_group * len(groups)), 10)
        elif isinstance(min_samples_per_group, int):
            min_samples_per_group = max(min_samples_per_group, 10)
        else:
            raise ValueError("min_samples_per_group must be either an int or a float.") 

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


# Function to fit DECODE-TS prototype grouping part
def fit(configs,
        ds_name,
        synthX,
        knn_ds_info: Union[dict, Munch],
        seed: int,
        logger = None,
        explanation_hyperparams = None,
        ):
    """
        Args:
            - configs: the configurations
            - ds_name: the name of the dataset
            - synthX: the synthetic data
            - synthY: the synthetic labels
            - knn_ds_info: dictionary created with KNN to identify the boundary and remaining samples + sample groups
            - data_typology: whether the data is synthetic 'synth' or real 'real'
            - explanation_hyperparams: the hyperparameters for the explanation module
    """

    # Handling the case where there are no hyperparams being provided (fall back to defaults)
    if explanation_hyperparams is None:
        explanation_hyperparams = load_explanation_hyperparams(configs = configs,
                                    ds_name = ds_name,
                                    seed = seed)

    # Handling the case where the knn_ds_info is not provided
    if knn_ds_info is None:
        raise ValueError("knn_ds_info must be provided, as it contains the information about the sample groups and boundary samples.")


    # 1. DOMAIN DISCRETIZATION
    y_bins = create_position_grid(bounds = (np.min(synthX), np.max(synthX)),
                            y_grid = explanation_hyperparams.discretization.y_grid,
                            eps = float(configs.general_configs.eps))
    synthX_position_grid = assign_to_grid(samples = synthX, y_bins = y_bins)
    synthX_chain_codes = create_chain_code_encoding(
        samples = synthX_position_grid,
        deg = explanation_hyperparams.discretization.chain_code_deg
        )

    explanation_info = Munch()

    for class_combo, info in knn_ds_info.items():

        # If the class combo has more than 2 classes, we skip it
        if len(class_combo) > 2:
            continue
        # Minor transformations for saving
        class_combo = tuple(int(x) for x in class_combo)
        class_combo = str(class_combo)
        explanation_info[class_combo] = Munch()

        # Retrieve combo samples
        combo_samples_idx = info['indexes']
        combo_samples_discrete_grid = synthX_position_grid[combo_samples_idx]
        combo_samples_chain_codes = synthX_chain_codes[combo_samples_idx]      

        # 2. COMPUTE TRANSITION PROBABILITIES + IDENTIFY TOP PATHS
        init_transition_probs, transition_probs = retrieve_path_probabilities_nb(
                n_timesteps = synthX.shape[1],
                position_grid = combo_samples_discrete_grid,
                y_grid = explanation_hyperparams.discretization.y_grid
            )        
        top_paths, top_log_probs = diverse_viterbi_paths_nb(
                initial_probs = init_transition_probs,
                transition_probs = transition_probs,
                n_paths = explanation_hyperparams.path_selection.n_viterbi_paths,
                eps = float(configs.general_configs.eps),
                penalty = explanation_hyperparams.path_selection.penalty,
                show_progress = False
            )      

        # 3. COMPUTE THE N MOST DIVERSE ONES TO BE USED AS THE "CENTROIDS"
        top_diverse_paths, top_diverse_log_probs, top_diverse_indices = select_n_diverse_paths_greedy(
                paths = top_paths, 
                log_probs = top_log_probs,
                w_dist = explanation_hyperparams.path_selection.w_dist, 
                metric = explanation_hyperparams.path_selection.metric,
                # N = explanation_hyperparams.path_selection.N
            )          

        # 4. CREATE ALSO CHAIN ENCODINGS
        top_diverse_paths_chain_codes = create_chain_code_encoding(
                samples = top_diverse_paths,
                deg = explanation_hyperparams.discretization.chain_code_deg
            )

        # 5. CLUSTER EACH INDIVIDUAL SAMPLE
        groups, distances = sample_grouping_nb(
                base_paths = top_diverse_paths,
                base_chain_codes = top_diverse_paths_chain_codes,
                sample_paths = combo_samples_discrete_grid,
                sample_chain_codes = combo_samples_chain_codes,
                metric = explanation_hyperparams.grouping.metric,
                w_path_dist = explanation_hyperparams.grouping.w_dist
            )
        corrected_groups = correct_groups(
                groups = groups,
                n_base_paths = top_diverse_paths.shape[0],
                distances = distances,
                min_samples_per_group = explanation_hyperparams.grouping.min_samples_per_group,
            )        

        # 6. GROUP CORRECTION
        final_groups = np.unique(corrected_groups)
        # final_top_paths, final_top_log_probs, final_top_chain_codes = top_diverse_paths[final_groups], top_diverse_log_probs[final_groups], top_diverse_paths_chain_codes[final_groups]
        # final_corrected_groups = np.searchsorted(final_groups, corrected_groups)  # Will correct indexes to match the new number of groups!

        # 7. STORING ALL RELEVANT INFORMATION IN THE RESPECTIVE DICTIONARY
        # explanation_info[class_combo].sample_idxs = combo_samples_idx
        # explanation_info[class_combo].group_labels = final_corrected_groups
        # explanation_info[class_combo].base_info = Munch(
        #         base_paths = final_top_paths,
        #         base_probs = final_top_log_probs,
        #         base_chain_codes = final_top_chain_codes,
        #         y_bins = y_bins
        #     )
        explanation_info[class_combo] = Munch(
            # Base variables are the final representations, after min_samples_per_group correction
            # base_paths = final_top_paths,
            # base_chain_codes = final_top_chain_codes,
            # base_probs = final_top_log_probs,
            ## Although only few groups may remain, we must store the information of all base paths...
            base_paths = top_diverse_paths,
            base_chain_codes = top_diverse_paths_chain_codes,
            base_log_probs = top_diverse_log_probs,
            # indices of the surviving groups, used to then analyse and filter out the unwanted ones
            final_group_idxs = final_groups, 
            # bins for discretisation of future variables
            y_bins = y_bins
        )
        # NOTE: explanation_info objective, when fitting, will only return the required information to be used at a prediction stage - base_paths + base_chain_codes, to compare with the new samples, and y_bins, to create the same discreitsation as in training

    return explanation_info


# Function to attribute a set of samples to an already created explanation object - predict
def predict(explanation_info: Union[dict, Munch],
            configs,
            ds_name,
            X,
            explanation_hyperparams,
            knn_ds_info: Union[dict, Munch],
            logger = None):

    # Handling the case where the knn_ds_info is not provided
    if knn_ds_info is None:
        raise ValueError("knn_ds_info must be provided, as it contains the information about the sample groups and boundary samples.")

    # Handling the case where there are no hyperparams being provided (fall back to defaults)
    if explanation_hyperparams is None:
        explanation_hyperparams = load_explanation_hyperparams(configs = configs,
                                    ds_name = ds_name,
                                    path = os.path.join(configs.folders.optimisations, 'exp_module', ds_name, 'hyperparams.yaml'))

    pred_info = Munch()

    for class_combo, info in knn_ds_info.items():

        try:
            # Handling the case where the class combo has more than 2 classes, we skip it
            if len(class_combo) > 2:
                continue
            class_combo = tuple(int(x) for x in class_combo)
            class_combo = str(class_combo)

            # Retrieve combo samples for the real data
            combo_samples_idx = info['indexes']
            combo_samples = X[combo_samples_idx]
            # Retrieve also the base paths and chain codes previously obtained
            base_paths = explanation_info[class_combo].base_paths
            base_chain_codes = explanation_info[class_combo].base_chain_codes

            # 1. DISCRETIZE THE DOMAIN
            y_bins = explanation_info[class_combo].y_bins
            combo_samples_discrete_grid = assign_to_grid(
                    samples = combo_samples,
                    y_bins = y_bins
                )
            combo_samples_chain_codes = create_chain_code_encoding(
                    samples = combo_samples_discrete_grid,
                    deg = explanation_hyperparams.discretization.chain_code_deg
                )

            # 2. ASSIGN EACH SAMPLE TO THE CLOSEST GROUP
            _, distances = sample_grouping_nb(
                    base_paths = base_paths,
                    base_chain_codes = base_chain_codes,
                    sample_paths = combo_samples_discrete_grid,
                    sample_chain_codes = combo_samples_chain_codes,
                    metric = explanation_hyperparams.grouping.metric,
                    w_path_dist = explanation_hyperparams.grouping.w_dist
                )
            # only consider the surviving groups from fitting
            target_group_idxs = explanation_info[class_combo].final_group_idxs
            filtered_distances = distances[:, target_group_idxs]
            groups = np.argmin(filtered_distances, axis = 1)

            # 3. STORING INFO IN THE REAL DATA EXPLANATION OBJECT
            pred_info[class_combo] = Munch(
                    sample_idxs = combo_samples_idx,
                    group_labels = groups,
                    sample_distances = distances
                )

        except Exception as e:
            if logger:
                logger.error(f"Error processing class combo {class_combo} for dataset {ds_name}: {e}")
            else:
                print(f"Error processing class combo {class_combo} for dataset {ds_name}: {e}")
            continue

    return pred_info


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