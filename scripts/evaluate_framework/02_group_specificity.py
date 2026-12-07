"""
    Test number 2, focused on comparing the grouping ability of the fitted prototypes, conducting metric comparisons under 3 scenarios:
    1. Direct - Distances between one prototype representative and its group of samples
    2. Inner class - Distances between one prototype representative and the samples of the same class, but not in its group
    3. Outer class - Distances between one prototype representative and the samples of a different class, not in its group
    The goal is to see if the prototypes are able to group samples of the same class together
    This should also take as an input argument the seed, as it shuold run each individual test metrics separately. 
    Only at post processing level should I aggregate results from different seeds.
"""

import argparse
import os
import joblib
import keras
from keras.models import load_model
from munch import Munch
import numba as nb
import numpy as np
import pandas as pd
import tqdm
from decode_ts.metrics import spline_metrics
from decode_ts.utils import decode_data, get_logger, handle_args, load_configs, load_processed_data, set_global_seed


MIN_COLS = ['min_mae', 'min_mse', 'min_rmse', 'min_smape']
MAX_COLS = ['max_mae', 'max_mse', 'max_rmse', 'max_smape']
AVG_COLS = ['mae', 'mse', 'rmse', 'smape']


@nb.njit(parallel=True, cache=True)
def _per_sample_errors_1rep(data: np.ndarray, rep: np.ndarray, abs_rep: np.ndarray):
    """
    Computes per-sample (mae, mse, smape) for a single representative vector against all N rows of data.
    Preserves exact IEEE-754 and NaN semantics (no fastmath).
    """
    n, T = data.shape
    row_mae = np.empty(n, dtype=np.float64)
    row_mse = np.empty(n, dtype=np.float64)
    row_smape = np.empty(n, dtype=np.float64)
    inv_T = 1.0 / T

    for i in nb.prange(n):
        s_mae = 0.0
        s_mse = 0.0
        s_smape = 0.0
        for t in range(T):
            x = data[i, t]
            diff = x - rep[t]
            adiff = abs(diff)
            s_mae += adiff
            s_mse += diff * diff
            denom = abs(x) + abs_rep[t]
            if denom < 1e-8:
                denom = 1e-8
            s_smape += (2.0 * adiff / denom) * 100.0
        row_mae[i] = s_mae * inv_T
        row_mse[i] = s_mse * inv_T
        row_smape[i] = s_smape * inv_T

    return row_mae, row_mse, row_smape


@nb.njit(cache=True)
def _aggregate_1rep_by_group(
    row_mae: np.ndarray,
    row_mse: np.ndarray,
    row_smape: np.ndarray,
    row_group: np.ndarray,
    n_groups: int,
):
    """
    Aggregates per-sample error arrays into n_groups + 1 buckets:
      0..n_groups-1 -> class sample groups
      n_groups      -> other_class (row_group == -1)
      -2            -> ignored (e.g. boundary samples)
    Propagates NaNs identically to np.min / np.max / np.mean.
    """
    n = row_mae.shape[0]
    nbuckets = n_groups + 1
    counts = np.zeros(nbuckets, dtype=np.int64)
    sum_mae = np.zeros(nbuckets, dtype=np.float64)
    min_mae = np.full(nbuckets, np.inf, dtype=np.float64)
    max_mae = np.full(nbuckets, -np.inf, dtype=np.float64)
    sum_mse = np.zeros(nbuckets, dtype=np.float64)
    min_mse = np.full(nbuckets, np.inf, dtype=np.float64)
    max_mse = np.full(nbuckets, -np.inf, dtype=np.float64)
    sum_smape = np.zeros(nbuckets, dtype=np.float64)
    min_smape = np.full(nbuckets, np.inf, dtype=np.float64)
    max_smape = np.full(nbuckets, -np.inf, dtype=np.float64)

    for i in range(n):
        rg = row_group[i]
        if rg == -2:
            continue
        b = n_groups if rg == -1 else rg

        v_mae = row_mae[i]
        v_mse = row_mse[i]
        v_smape = row_smape[i]

        counts[b] += 1
        sum_mae[b] += v_mae
        sum_mse[b] += v_mse
        sum_smape[b] += v_smape

        if np.isnan(v_mae) or v_mae < min_mae[b]:
            min_mae[b] = v_mae
        if np.isnan(v_mae) or v_mae > max_mae[b]:
            max_mae[b] = v_mae

        if np.isnan(v_mse) or v_mse < min_mse[b]:
            min_mse[b] = v_mse
        if np.isnan(v_mse) or v_mse > max_mse[b]:
            max_mse[b] = v_mse

        if np.isnan(v_smape) or v_smape < min_smape[b]:
            min_smape[b] = v_smape
        if np.isnan(v_smape) or v_smape > max_smape[b]:
            max_smape[b] = v_smape

    return (
        counts,
        sum_mae, min_mae, max_mae,
        sum_mse, min_mse, max_mse,
        sum_smape, min_smape, max_smape,
    )


@nb.njit(parallel=True, cache=True)
def _compute_batch_3bucket_metrics(
    data: np.ndarray,
    row_group: np.ndarray,
    reps: np.ndarray,
    abs_reps: np.ndarray,
    target_groups: np.ndarray,
    n_blocks: int,
):
    """
    Single-pass cache-friendly parallel kernel computing (direct, inner_class, different_class)
    sufficient statistics for K representatives against all N rows of `data`.

    Buckets per representative k:
      0 = direct          (row_group[i] == target_groups[k])
      1 = inner_class     (row_group[i] >= 0 and row_group[i] != target_groups[k])
      2 = different_class (row_group[i] == -1)
      (row_group[i] == -2 is ignored, e.g. boundary samples)
    """
    n, T = data.shape
    K = reps.shape[0]
    inv_T = 1.0 / T

    b_counts = np.zeros((n_blocks, K, 3), dtype=np.int64)
    b_sum_mae = np.zeros((n_blocks, K, 3), dtype=np.float64)
    b_min_mae = np.full((n_blocks, K, 3), np.inf, dtype=np.float64)
    b_max_mae = np.full((n_blocks, K, 3), -np.inf, dtype=np.float64)
    b_sum_mse = np.zeros((n_blocks, K, 3), dtype=np.float64)
    b_min_mse = np.full((n_blocks, K, 3), np.inf, dtype=np.float64)
    b_max_mse = np.full((n_blocks, K, 3), -np.inf, dtype=np.float64)
    b_sum_smape = np.zeros((n_blocks, K, 3), dtype=np.float64)
    b_min_smape = np.full((n_blocks, K, 3), np.inf, dtype=np.float64)
    b_max_smape = np.full((n_blocks, K, 3), -np.inf, dtype=np.float64)

    for b in nb.prange(n_blocks):
        start = (b * n) // n_blocks
        end = ((b + 1) * n) // n_blocks
        abs_x = np.empty(T, dtype=np.float64)

        for i in range(start, end):
            rg = row_group[i]
            if rg == -2:
                continue
            for t in range(T):
                abs_x[t] = abs(data[i, t])

            for k in range(K):
                if rg == -1:
                    bucket = 2
                elif rg == target_groups[k]:
                    bucket = 0
                else:
                    bucket = 1

                s_mae = 0.0
                s_mse = 0.0
                s_smape = 0.0
                for t in range(T):
                    diff = data[i, t] - reps[k, t]
                    adiff = abs(diff)
                    s_mae += adiff
                    s_mse += diff * diff
                    denom = abs_x[t] + abs_reps[k, t]
                    if denom < 1e-8:
                        denom = 1e-8
                    s_smape += (2.0 * adiff / denom) * 100.0

                r_mae = s_mae * inv_T
                r_mse = s_mse * inv_T
                r_smape = s_smape * inv_T

                b_counts[b, k, bucket] += 1
                b_sum_mae[b, k, bucket] += r_mae
                b_sum_mse[b, k, bucket] += r_mse
                b_sum_smape[b, k, bucket] += r_smape

                if np.isnan(r_mae) or r_mae < b_min_mae[b, k, bucket]:
                    b_min_mae[b, k, bucket] = r_mae
                if np.isnan(r_mae) or r_mae > b_max_mae[b, k, bucket]:
                    b_max_mae[b, k, bucket] = r_mae

                if np.isnan(r_mse) or r_mse < b_min_mse[b, k, bucket]:
                    b_min_mse[b, k, bucket] = r_mse
                if np.isnan(r_mse) or r_mse > b_max_mse[b, k, bucket]:
                    b_max_mse[b, k, bucket] = r_mse

                if np.isnan(r_smape) or r_smape < b_min_smape[b, k, bucket]:
                    b_min_smape[b, k, bucket] = r_smape
                if np.isnan(r_smape) or r_smape > b_max_smape[b, k, bucket]:
                    b_max_smape[b, k, bucket] = r_smape

    counts = np.zeros((K, 3), dtype=np.int64)
    sum_mae = np.zeros((K, 3), dtype=np.float64)
    min_mae = np.full((K, 3), np.inf, dtype=np.float64)
    max_mae = np.full((K, 3), -np.inf, dtype=np.float64)
    sum_mse = np.zeros((K, 3), dtype=np.float64)
    min_mse = np.full((K, 3), np.inf, dtype=np.float64)
    max_mse = np.full((K, 3), -np.inf, dtype=np.float64)
    sum_smape = np.zeros((K, 3), dtype=np.float64)
    min_smape = np.full((K, 3), np.inf, dtype=np.float64)
    max_smape = np.full((K, 3), -np.inf, dtype=np.float64)

    for k in range(K):
        for bucket in range(3):
            for b in range(n_blocks):
                c = b_counts[b, k, bucket]
                if c == 0:
                    continue
                counts[k, bucket] += c
                sum_mae[k, bucket] += b_sum_mae[b, k, bucket]
                sum_mse[k, bucket] += b_sum_mse[b, k, bucket]
                sum_smape[k, bucket] += b_sum_smape[b, k, bucket]

                v = b_min_mae[b, k, bucket]
                if np.isnan(v) or v < min_mae[k, bucket]:
                    min_mae[k, bucket] = v
                v = b_max_mae[b, k, bucket]
                if np.isnan(v) or v > max_mae[k, bucket]:
                    max_mae[k, bucket] = v

                v = b_min_mse[b, k, bucket]
                if np.isnan(v) or v < min_mse[k, bucket]:
                    min_mse[k, bucket] = v
                v = b_max_mse[b, k, bucket]
                if np.isnan(v) or v > max_mse[k, bucket]:
                    max_mse[k, bucket] = v

                v = b_min_smape[b, k, bucket]
                if np.isnan(v) or v < min_smape[k, bucket]:
                    min_smape[k, bucket] = v
                v = b_max_smape[b, k, bucket]
                if np.isnan(v) or v > max_smape[k, bucket]:
                    max_smape[k, bucket] = v

    return (
        counts,
        sum_mae, min_mae, max_mae,
        sum_mse, min_mse, max_mse,
        sum_smape, min_smape, max_smape,
    )


def _nan_metric_row(metric_type: str, sample_group: int, rep_type: str) -> dict:
    return {
        'mae': np.nan,
        'mse': np.nan,
        'rmse': np.nan,
        'smape': np.nan,
        'max_mae': np.nan,
        'max_mse': np.nan,
        'max_rmse': np.nan,
        'max_smape': np.nan,
        'min_mae': np.nan,
        'min_mse': np.nan,
        'min_rmse': np.nan,
        'min_smape': np.nan,
        'type': metric_type,
        'group': sample_group,
        'representation_type': rep_type,
    }


def _stats_to_metric_row(
    count: int,
    s_mae: float, mn_mae: float, mx_mae: float,
    s_mse: float, mn_mse: float, mx_mse: float,
    s_smape: float, mn_smape: float, mx_smape: float,
    metric_type: str,
    sample_group: int,
    rep_type: str,
) -> dict:
    if count == 0:
        return _nan_metric_row(metric_type, sample_group, rep_type)
    avg_mae = s_mae / count
    avg_mse = s_mse / count
    avg_rmse = float(np.sqrt(avg_mse))
    avg_smape = s_smape / count
    return {
        'mae': avg_mae,
        'mse': avg_mse,
        'rmse': avg_rmse,
        'smape': avg_smape,
        'max_mae': mx_mae,
        'max_mse': mx_mse,
        'max_rmse': float(np.sqrt(mx_mse)),
        'max_smape': mx_smape,
        'min_mae': mn_mae,
        'min_mse': mn_mse,
        'min_rmse': float(np.sqrt(mn_mse)),
        'min_smape': mn_smape,
        'type': metric_type,
        'group': sample_group,
        'representation_type': rep_type,
    }


def _combine_inner_buckets(bucket_stats, sample_group: int, n_groups: int):
    (
        counts,
        sum_mae, min_mae, max_mae,
        sum_mse, min_mse, max_mse,
        sum_smape, min_smape, max_smape,
    ) = bucket_stats

    total_c = 0
    s_mae = 0.0
    mn_mae = np.inf
    mx_mae = -np.inf
    s_mse = 0.0
    mn_mse = np.inf
    mx_mse = -np.inf
    s_smape = 0.0
    mn_smape = np.inf
    mx_smape = -np.inf

    for b in range(n_groups):
        if b == sample_group:
            continue
        c = int(counts[b])
        if c == 0:
            continue
        total_c += c
        s_mae += sum_mae[b]
        s_mse += sum_mse[b]
        s_smape += sum_smape[b]

        v = min_mae[b]
        if np.isnan(v) or v < mn_mae:
            mn_mae = v
        v = max_mae[b]
        if np.isnan(v) or v > mx_mae:
            mx_mae = v

        v = min_mse[b]
        if np.isnan(v) or v < mn_mse:
            mn_mse = v
        v = max_mse[b]
        if np.isnan(v) or v > mx_mse:
            mx_mse = v

        v = min_smape[b]
        if np.isnan(v) or v < mn_smape:
            mn_smape = v
        v = max_smape[b]
        if np.isnan(v) or v > mx_smape:
            mx_smape = v

    return total_c, s_mae, mn_mae, mx_mae, s_mse, mn_mse, mx_mse, s_smape, mn_smape, mx_smape


def compute_group_combo_rows(
    data_f64: np.ndarray,
    group_idxs: np.ndarray,
    other_class_idxs: np.ndarray,
    group_labels: np.ndarray,
    group_representations: dict,
    group_sample_count: np.ndarray,
    dataset_rep_cache: dict,
    min_group_samples: int = 2,
    logger=None,
    group_combo=None,
    model_name: str = "",
    data_type: str = "",
) -> list[dict]:
    """
    Computes all (direct, inner_class, different_class) metric row dicts for a single group_combo,
    where `other_class_idxs` contains only the pure single-class samples from other classes (excluding boundary combos).
    Prototype groups with fewer than `min_group_samples` samples (default 2, excluding empty and singleton groups
    whose in-sample direct error is trivially 0) are skipped as evaluated prototypes, while their samples still
    remain in `row_group` for other groups' inner_class and different_class evaluations.
    """
    n_samples = data_f64.shape[0]
    n_groups = len(group_sample_count)

    # Collect active (rep_type, sample_group, rep_vec) entries in exact iteration order
    active_items = []
    for rep_type, rep in group_representations.items():
        for sample_group in range(n_groups):
            group_count = int(group_sample_count[sample_group])
            if group_count < min_group_samples:
                if logger is not None:
                    logger.warning(
                        f"Group {group_combo} for model {model_name} and data type {data_type} "
                        f"has {group_count} sample(s) (< {min_group_samples}) in sample group {sample_group} "
                        f"for representation {rep_type}. Skipping."
                    )
                continue
            rep_vec = np.ascontiguousarray(rep[sample_group], dtype=np.float64)
            active_items.append((rep_type, sample_group, rep_vec))

    if not active_items:
        return []

    # Build row_group: -2 = ignored (boundary), -1 = other pure classes, 0..n_groups-1 = same class groups
    row_group = np.full(n_samples, -2, dtype=np.int32)
    group_ok = (
        len(group_idxs) == 0
        or (
            int(group_idxs.min()) >= 0
            and int(group_idxs.max()) < n_samples
            and int(group_labels.min()) >= 0
            and int(group_labels.max()) < n_groups
        )
    )
    other_ok = (
        len(other_class_idxs) == 0
        or (int(other_class_idxs.min()) >= 0 and int(other_class_idxs.max()) < n_samples)
    )
    use_fast_partition = False
    if group_ok and other_ok:
        if len(other_class_idxs) > 0:
            row_group[other_class_idxs] = -1
        if len(group_idxs) > 0:
            row_group[group_idxs] = group_labels
        if (
            int(np.count_nonzero(row_group == -1)) == len(other_class_idxs)
            and int(np.count_nonzero(row_group >= 0)) == len(group_idxs)
        ):
            use_fast_partition = True

    # Fallback path (exact reference semantics if indices ever contain duplicates/overlap)
    if not use_fast_partition:
        group_data = data_f64[group_idxs]
        other_class_data = data_f64[other_class_idxs]
        rows = []
        for rep_type, sample_group, rep_vec in active_items:
            group_samples = group_data[group_labels == sample_group]
            direct_metrics = spline_metrics(rep_vec, group_samples)
            direct_metrics['type'] = 'direct'
            direct_metrics['group'] = sample_group
            direct_metrics['representation_type'] = rep_type

            remaining_samples = group_data[group_labels != sample_group]
            inner_class_metrics = spline_metrics(rep_vec, remaining_samples)
            inner_class_metrics['type'] = 'inner_class'
            inner_class_metrics['group'] = sample_group
            inner_class_metrics['representation_type'] = rep_type

            different_class_metrics = spline_metrics(rep_vec, other_class_data)
            different_class_metrics['type'] = 'different_class'
            different_class_metrics['group'] = sample_group
            different_class_metrics['representation_type'] = rep_type

            rows.append(direct_metrics)
            rows.append(inner_class_metrics)
            rows.append(different_class_metrics)
        return rows

    # Classify non-NaN reps: dataset-cached (e.g. global_median), multi-group (e.g. per_class_median), or batched single-group
    rep_bytes_groups: dict[bytes, set[int]] = {}
    rep_bytes_vec: dict[bytes, np.ndarray] = {}
    cache_candidates: set[bytes] = set()
    item_meta = []

    for rep_type, sample_group, rep_vec in active_items:
        if np.isnan(rep_vec).any():
            item_meta.append((rep_type, sample_group, None))
            continue
        rb = rep_vec.tobytes()
        item_meta.append((rep_type, sample_group, rb))
        if rb not in rep_bytes_groups:
            rep_bytes_groups[rb] = {sample_group}
            rep_bytes_vec[rb] = rep_vec
        else:
            rep_bytes_groups[rb].add(sample_group)
        if rep_type == 'global_median' or rb in dataset_rep_cache:
            cache_candidates.add(rb)

    multi_group_buckets = {}
    batch_key_to_idx: dict[tuple[bytes, int], int] = {}
    batch_reps = []
    batch_target_groups = []

    for rb, groups_set in rep_bytes_groups.items():
        if rb in cache_candidates:
            if rb not in dataset_rep_cache:
                rv = rep_bytes_vec[rb]
                dataset_rep_cache[rb] = _per_sample_errors_1rep(data_f64, rv, np.abs(rv))
            row_mae, row_mse, row_smape = dataset_rep_cache[rb]
            multi_group_buckets[rb] = _aggregate_1rep_by_group(row_mae, row_mse, row_smape, row_group, n_groups)
        elif len(groups_set) > 1:
            rv = rep_bytes_vec[rb]
            row_mae, row_mse, row_smape = _per_sample_errors_1rep(data_f64, rv, np.abs(rv))
            multi_group_buckets[rb] = _aggregate_1rep_by_group(row_mae, row_mse, row_smape, row_group, n_groups)
        else:
            g = next(iter(groups_set))
            key = (rb, g)
            batch_key_to_idx[key] = len(batch_reps)
            batch_reps.append(rep_bytes_vec[rb])
            batch_target_groups.append(g)

    batch_stats = None
    if batch_reps:
        reps_arr = np.ascontiguousarray(np.vstack(batch_reps), dtype=np.float64)
        abs_reps_arr = np.abs(reps_arr)
        target_groups_arr = np.asarray(batch_target_groups, dtype=np.int32)
        if n_samples < 256:
            n_blocks = 1
        else:
            n_blocks = max(1, min(nb.get_num_threads() * 2, (n_samples + 127) // 128))
        batch_stats = _compute_batch_3bucket_metrics(
            data_f64, row_group, reps_arr, abs_reps_arr, target_groups_arr, n_blocks
        )

    # Assemble output rows in exact original order
    rows = []
    for rep_type, sample_group, rb in item_meta:
        if rb is None:
            rows.append(_nan_metric_row('direct', sample_group, rep_type))
            rows.append(_nan_metric_row('inner_class', sample_group, rep_type))
            rows.append(_nan_metric_row('different_class', sample_group, rep_type))
            continue

        if rb in multi_group_buckets:
            bs = multi_group_buckets[rb]
            (
                b_counts,
                b_sum_mae, b_min_mae, b_max_mae,
                b_sum_mse, b_min_mse, b_max_mse,
                b_sum_smape, b_min_smape, b_max_smape,
            ) = bs
            # Direct
            rows.append(_stats_to_metric_row(
                int(b_counts[sample_group]),
                b_sum_mae[sample_group], b_min_mae[sample_group], b_max_mae[sample_group],
                b_sum_mse[sample_group], b_min_mse[sample_group], b_max_mse[sample_group],
                b_sum_smape[sample_group], b_min_smape[sample_group], b_max_smape[sample_group],
                'direct', sample_group, rep_type,
            ))
            # Inner class
            ic = _combine_inner_buckets(bs, sample_group, n_groups)
            rows.append(_stats_to_metric_row(
                ic[0], ic[1], ic[2], ic[3], ic[4], ic[5], ic[6], ic[7], ic[8], ic[9],
                'inner_class', sample_group, rep_type,
            ))
            # Different class (bucket n_groups)
            rows.append(_stats_to_metric_row(
                int(b_counts[n_groups]),
                b_sum_mae[n_groups], b_min_mae[n_groups], b_max_mae[n_groups],
                b_sum_mse[n_groups], b_min_mse[n_groups], b_max_mse[n_groups],
                b_sum_smape[n_groups], b_min_smape[n_groups], b_max_smape[n_groups],
                'different_class', sample_group, rep_type,
            ))
        else:
            k = batch_key_to_idx[(rb, sample_group)]
            (
                counts,
                sum_mae, min_mae, max_mae,
                sum_mse, min_mse, max_mse,
                sum_smape, min_smape, max_smape,
            ) = batch_stats
            for bucket, mtype in ((0, 'direct'), (1, 'inner_class'), (2, 'different_class')):
                rows.append(_stats_to_metric_row(
                    int(counts[k, bucket]),
                    sum_mae[k, bucket], min_mae[k, bucket], max_mae[k, bucket],
                    sum_mse[k, bucket], min_mse[k, bucket], max_mse[k, bucket],
                    sum_smape[k, bucket], min_smape[k, bucket], max_smape[k, bucket],
                    mtype, sample_group, rep_type,
                ))

    return rows


def weighted_nan_average(x, weights):
    values = x.to_numpy(dtype=float)
    weights = np.asarray(weights, dtype=float)

    if len(weights) != len(x):
        raise ValueError("Weights and values must have the same length.")

    if np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Weights must be finite and non-negative.")

    result = []

    for col_idx in range(values.shape[1]):
        col = values[:, col_idx]

        # Keep only valid values with positive weights
        valid = np.isfinite(col) & (weights > 0)
        valid_values = col[valid]
        valid_weights = weights[valid]

        if len(valid_values) == 0:
            result.append(np.nan)
        elif len(valid_values) == 1:
            result.append(valid_values[0])
        else:
            result.append(np.average(valid_values, weights=valid_weights))

    return pd.Series(result, index=x.columns)


def aggregate_specificity_df(
    df: pd.DataFrame,
    group_cols: list[str],
    weights: np.ndarray,
    min_cols: list[str] = MIN_COLS,
    max_cols: list[str] = MAX_COLS,
    avg_cols: list[str] = AVG_COLS,
) -> pd.DataFrame:
    """
    Vectorized equivalent of:
      min_vals = df.groupby(group_cols)[min_cols].min()
      max_vals = df.groupby(group_cols)[max_cols].max()
      avg_vals = df.groupby(group_cols)[avg_cols].apply(weighted_nan_average)
      pd.concat([min_vals, max_vals, avg_vals], axis=1).reset_index()
    """
    weights = np.asarray(weights, dtype=np.float64)
    if len(weights) != len(df):
        raise ValueError("Weights and values must have the same length.")
    if np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Weights must be finite and non-negative.")

    grouped = df.groupby(group_cols, sort=True)
    min_vals = grouped[min_cols].min()
    max_vals = grouped[max_cols].max()

    codes = grouped.ngroup().to_numpy()
    n_groups = len(min_vals)

    avg_values = df[avg_cols].to_numpy(dtype=np.float64)
    avg_out = np.full((n_groups, len(avg_cols)), np.nan, dtype=np.float64)
    pos_w = weights > 0

    for col_idx in range(len(avg_cols)):
        col = avg_values[:, col_idx]
        valid = np.isfinite(col) & pos_w
        counts = np.bincount(codes[valid], minlength=n_groups)
        safe_vals = np.where(valid, col, 0.0)
        safe_w = np.where(valid, weights, 0.0)

        w_sum = np.bincount(codes, weights=safe_w, minlength=n_groups)
        wv_sum = np.bincount(codes, weights=safe_vals * safe_w, minlength=n_groups)
        v_sum = np.bincount(codes, weights=safe_vals, minlength=n_groups)

        out_col = avg_out[:, col_idx]
        one_mask = counts == 1
        multi_mask = counts > 1
        out_col[one_mask] = v_sum[one_mask]
        out_col[multi_mask] = wv_sum[multi_mask] / w_sum[multi_mask]

    avg_vals = pd.DataFrame(avg_out, index=min_vals.index, columns=avg_cols)
    return pd.concat([min_vals, max_vals, avg_vals], axis=1).reset_index()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--seed", type=int, required=True, help="Seed for reproducibility")
    parser.add_argument("-d", "--dataset", nargs='+', help="Whether to use a specific dataset or all", default=['all'], type=str)
    parser.add_argument("-m", "--model", nargs="+", help="Whether to use a specific model or all", default=['all'], type=str)
    parser.add_argument(
        "--min-group-samples",
        type=int,
        default=2,
        help="Minimum number of samples required in a prototype group to evaluate it (default: 2 to skip empty/singleton groups)",
    )

    return parser.parse_args()


if __name__ == '__main__':

    configs = load_configs()
    log_dir = os.path.join(configs.folders.logs, 'evaluation')
    os.makedirs(log_dir, exist_ok=True)
    logger = get_logger(__file__, logs_dir=log_dir)
    logger.info("Script started")

    args = parse_args()
    if args.min_group_samples < 1:
        raise ValueError("--min-group-samples must be >= 1")
    set_global_seed(args.seed)

    # Some initial configs based on the given arguments
    args = handle_args(args, configs)

    target_results_path = os.path.join(configs.folders.results, 'evaluation', '02_group_specificity', f'seed_{args.seed}')
    os.makedirs(target_results_path, exist_ok=True)

    # Accumulators (concatenated once at the end to avoid O(M^2) DataFrame copies)
    all_overall_parts = []
    avg_per_combo_parts = []
    avg_parts = []

    logger.info("Script started")

    for ds_name in tqdm.tqdm(args.dataset, desc='Datasets'):

        logger.info(f"Processing dataset: {ds_name}")

        # Load all possible relevant information
        try:
            # real and sobol test data
            _, _, _, _, testX, testY = load_processed_data(ds_name=ds_name.lower(), seed=args.seed, processed_data_path=configs.folders.data)
            encoded_sobolX = np.load(os.path.join(configs.folders.data, ds_name.lower(), f"seed_{args.seed}", 'sobol_encoded_dataset.npy'))
            ae = load_model(os.path.join(configs.folders.models, ds_name.lower(), f"seed_{args.seed}", 'autoencoder.keras'), compile=False)
            decoder = ae.get_layer('decoder')
            sobol_testX = decode_data(decoder, encoded_sobolX)
            del ae, decoder
            keras.backend.clear_session()

            # real and sobol predicted object
            real_decode_ts_preds = joblib.load(os.path.join(configs.folders.results, "decode_ts_predictions", ds_name.lower(), f"seed_{args.seed}", "real_info.joblib"))
            sobol_decode_ts_preds = joblib.load(os.path.join(configs.folders.results, "decode_ts_predictions", ds_name.lower(), f"seed_{args.seed}", "sobol_info.joblib"))

            # real and sobol different prototype group representations
            real_representations = joblib.load(os.path.join(configs.folders.results, "prototype_representations", ds_name.lower(), f"seed_{args.seed}", 'real_representations.joblib'))
            sobol_representations = joblib.load(os.path.join(configs.folders.results, "prototype_representations", ds_name.lower(), f"seed_{args.seed}", 'sobol_representations.joblib'))
            # real and sobol group sample counts
            real_group_counts = joblib.load(os.path.join(configs.folders.results, "prototype_representations", ds_name.lower(), f"seed_{args.seed}", 'real_individual_group_counts.joblib'))
            sobol_group_counts = joblib.load(os.path.join(configs.folders.results, "prototype_representations", ds_name.lower(), f"seed_{args.seed}", 'sobol_individual_group_counts.joblib'))

        except Exception as e:
            logger.warning(f"Dataset {ds_name} has not yet been fully processed. Error: {e}\nSkipping analysis for the dataset")
            continue

        logger.debug(f"Successfully loaded all relevant information for dataset {ds_name} with seed {args.seed}")

        data_to_be_processed = Munch(
            real=Munch(
                data=testX,
                prediction_object=real_decode_ts_preds,
                representations=real_representations,
                group_counts=real_group_counts
            ),
            sobol=Munch(
                data=sobol_testX,
                prediction_object=sobol_decode_ts_preds,
                representations=sobol_representations,
                group_counts=sobol_group_counts
            )
        )

        logger.debug(f"Processing data for dataset {ds_name} with seed {args.seed}")

        # NOTE: automatically processing all the data types (real and sobol) in a single loop, to avoid code duplication
        for data_type, data_info in tqdm.tqdm(data_to_be_processed.items(), desc='Data types', leave=False):

            # Convert once to C-contiguous float64 for fast SIMD reads and exact dtype alignment with float64 reps
            data_f64 = np.ascontiguousarray(data_info.data, dtype=np.float64)
            prediction_object = data_info.prediction_object
            representations = data_info.representations
            group_counts = data_info.group_counts

            dataset_rep_cache = {}
            aux_average_class_combos_parts = []

            for model_name in tqdm.tqdm(args.model, desc='Models', leave=False):

                if model_name not in representations.keys():
                    logger.warning(f"Model {model_name} not found in the predictions for dataset {ds_name} and data type {data_type}. Skipping.")
                    continue

                logger.debug(f"Processing model {model_name} for dataset {ds_name} and data type {data_type}")

                for group_combo in representations[model_name].keys():

                    # NOTE: group_combo is a tuple of the form (C1, C2) for instance. However, we only focus on the single class groups, whose length is 4 - (C,)
                    if len(group_combo) > 4:
                        continue

                    group_idxs = np.asarray(prediction_object[model_name][group_combo]['sample_idxs'], dtype=np.int64)
                    # Only pure single-class samples from other classes (excluding boundary combos)
                    other_idx_parts = [
                        np.asarray(other_info['sample_idxs'], dtype=np.int64)
                        for other_combo, other_info in prediction_object[model_name].items()
                        if len(other_combo) <= 4 and other_combo != group_combo
                    ]
                    other_class_idxs = np.concatenate(other_idx_parts) if other_idx_parts else np.empty(0, dtype=np.int64)
                    group_labels = np.asarray(prediction_object[model_name][group_combo]['group_labels'], dtype=np.int32)
                    group_representations = representations[model_name][group_combo]
                    group_sample_count = np.asarray(group_counts[model_name][group_combo])

                    rows = compute_group_combo_rows(
                        data_f64=data_f64,
                        group_idxs=group_idxs,
                        other_class_idxs=other_class_idxs,
                        group_labels=group_labels,
                        group_representations=group_representations,
                        group_sample_count=group_sample_count,
                        dataset_rep_cache=dataset_rep_cache,
                        min_group_samples=args.min_group_samples,
                        logger=logger,
                        group_combo=group_combo,
                        model_name=model_name,
                        data_type=data_type,
                    )
                    if not rows:
                        continue

                    per_group_aux = pd.DataFrame(rows)

                    row_weights = group_sample_count[per_group_aux['group'].to_numpy(dtype=np.int64)]
                    per_group_avg_aux = aggregate_specificity_df(
                        per_group_aux,
                        group_cols=['type', 'representation_type'],
                        weights=row_weights,
                    )

                    combo_str = str(group_combo)
                    per_group_avg_aux.insert(0, 'dataset', ds_name)
                    per_group_avg_aux.insert(1, 'data_type', data_type)
                    per_group_avg_aux.insert(2, 'model', model_name)
                    per_group_avg_aux.insert(3, 'group_combo', combo_str)
                    per_group_aux.insert(0, 'dataset', ds_name)
                    per_group_aux.insert(1, 'data_type', data_type)
                    per_group_aux.insert(2, 'model', model_name)
                    per_group_aux.insert(3, 'group_combo', combo_str)

                    aux_average_class_combos_parts.append(per_group_avg_aux)
                    avg_per_combo_parts.append(per_group_avg_aux)
                    all_overall_parts.append(per_group_aux)

                logger.debug(f"Successfully processed dataset {ds_name} and model {model_name}, with data type {data_type}.")

            # Creating the final averaged df across all class combos (weighted only by evaluated groups)
            group_combo_weights = {
                model: {
                    str(combo): int(np.sum(np.asarray(counts)[np.asarray(counts) >= args.min_group_samples]))
                    for combo, counts in model_counts.items()
                }
                for model, model_counts in group_counts.items()
            }
            if aux_average_class_combos_parts:
                df = pd.concat(aux_average_class_combos_parts, ignore_index=True)
                combo_weights = np.array(
                    [
                        group_combo_weights[model][combo]
                        for model, combo in zip(df['model'], df['group_combo'])
                    ],
                    dtype=np.float64,
                )
                group_cols = ['dataset', 'data_type', 'model', 'type', 'representation_type']
                final_df = aggregate_specificity_df(df, group_cols=group_cols, weights=combo_weights)
                avg_parts.append(final_df)

            logger.debug(f"Successfully processed dataset {ds_name} with data type {data_type} and all models")

        logger.info(f"Successfully processed all models under dataset {ds_name}\n")

    all_overall_df = pd.concat(all_overall_parts, ignore_index=True) if all_overall_parts else pd.DataFrame()
    avg_per_combo_df = pd.concat(avg_per_combo_parts, ignore_index=True) if avg_per_combo_parts else pd.DataFrame()
    avg_df = pd.concat(avg_parts, ignore_index=True) if avg_parts else pd.DataFrame()

    # Storing the final results, but separating them by data type
    if not all_overall_df.empty:
        for name, group_df in all_overall_df.groupby(['data_type']):
            group_df.to_csv(os.path.join(target_results_path, f'all_group_specificity_metrics_{name}.csv'), index=False)
    if not avg_per_combo_df.empty:
        for name, group_df in avg_per_combo_df.groupby(['data_type']):
            group_df.to_csv(os.path.join(target_results_path, f'avg_per_combo_group_specificity_metrics_{name}.csv'), index=False)
    if not avg_df.empty:
        for name, group_df in avg_df.groupby(['data_type']):
            group_df.to_csv(os.path.join(target_results_path, f'avg_group_specificity_metrics_{name}.csv'), index=False)

    logger.info("Finished script\n\n\n")
