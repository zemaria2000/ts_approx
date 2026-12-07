"""
    Script with different metrics to evaluate the results
"""

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, matthews_corrcoef, f1_score, accuracy_score, precision_score, recall_score


# Reconstruction error metrics for the autoencoder
def reconstruction_error_metrics(y_true, y_pred):
    """
    Computes the reconstruction error metrics for the autoencoder.
    Args:
        y_true: The true values.
        y_pred: The predicted values.
    Returns:
        A dictionary containing the reconstruction error metrics.
    """

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    return {
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'r2': r2
    }

def classification_metrics(y_true, y_pred):
    """
    Computes the classification metrics for the classifier.
    Args:
        y_true: The true values.
        y_pred: The predicted values.
    """
    
    mcc = matthews_corrcoef(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted')
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')

    return {
        'mcc': mcc,
        'f1': f1,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall
    }

def xai_metrics(true_labels, bb_preds, surrogate_preds, n_classes):
    """
    Computes the XAI metrics for the surrogate model.
    Args:
        true_labels: The true labels.
        bb_preds: The black-box model predictions.
        surrogate_preds: The surrogate model predictions.
        n_classes: The number of classes in the classification problem.
    Returns:
        A dictionary containing the XAI metrics.
    """

    fidelity = fidelity_score(bb_preds, surrogate_preds)
    correctness = correctness_score(true_labels, surrogate_preds)
    jaccard = jaccard_similarity(bb_preds, surrogate_preds, n_classes)

    return {
        'fidelity': fidelity,
        'correctness': correctness,
        'jaccard': jaccard
    }

def spline_metrics(spline, vals):
    """
    Computes the spline metrics for the spline approximation.
    Args:
        spline: The spline approximation.
        vals: The true values.
    """

    spline_data = np.asarray(spline)
    vals_data = np.asarray(vals)

    if vals_data.shape[0] == 0:  # NOTE: no vals data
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
            'min_smape': np.nan
        }

    diff = vals_data - spline_data
    abs_diff = np.abs(diff)
    sq_diff = diff * diff
    denom = np.maximum(np.abs(vals_data) + np.abs(spline_data), 1e-8)
    smape_vals = (2.0 * abs_diff) / denom * 100.0

    per_sample_mae = np.mean(abs_diff, axis=1)
    per_sample_mse = np.mean(sq_diff, axis=1)
    per_sample_smape = np.mean(smape_vals, axis=1)

    # Average metrics values
    avg_mae = np.mean(per_sample_mae)
    avg_mse = np.mean(per_sample_mse)
    avg_rmse = np.sqrt(avg_mse)
    avg_smape = np.mean(per_sample_smape)

    # Max metrics values
    max_mae = np.max(per_sample_mae)
    max_mse = np.max(per_sample_mse)
    max_rmse = np.sqrt(max_mse)
    max_smape = np.max(per_sample_smape)

    # Min metrics values
    min_mae = np.min(per_sample_mae)
    min_mse = np.min(per_sample_mse)
    min_rmse = np.sqrt(min_mse)
    min_smape = np.min(per_sample_smape)

    return {
        'mae': avg_mae,
        'mse': avg_mse,
        'rmse': avg_rmse,
        'smape': avg_smape,
        'max_mae': max_mae,
        'max_mse': max_mse,
        'max_rmse': max_rmse,
        'max_smape': max_smape,
        'min_mae': min_mae,
        'min_mse': min_mse,
        'min_rmse': min_rmse,
        'min_smape': min_smape
    }


#################################################

# Symmetric Mean Absolute Percentage Error (SMAPE)
def smape(y_true, y_pred, epsilon=1e-8, per_sample = False):
    
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    numerator = (2 * np.abs(y_true - y_pred))
    denominator = (np.abs(y_true) + np.abs(y_pred))

    if per_sample:
        smape_values = numerator / np.maximum(denominator, epsilon) * 100
        return np.mean(smape_values, axis = 1)
    else:
        numerator = numerator.flatten()
        denominator = denominator.flatten()
        smape_values = numerator / np.maximum(denominator, epsilon) * 100
        return np.mean(smape_values)

def mae(y_true, y_pred, per_sample = False):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    diff = np.abs(y_true - y_pred)

    if per_sample:
        return np.mean(diff, axis = 1)
    else:
        return np.mean(diff.flatten())


def mse(y_true, y_pred, per_sample = False):
    
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    diff = (y_true - y_pred)

    if per_sample:
        return np.mean(diff ** 2, axis = 1)
    else:
        return np.mean((diff ** 2).flatten())

def rmse(y_true, y_pred, per_sample = False):
    
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    diff = (y_true - y_pred)

    if per_sample:
        return np.sqrt(np.mean(diff ** 2, axis = 1))
    else:
        diff = diff.flatten()
        return np.sqrt(np.mean(diff ** 2))


def normalized_entropy_imbalance(class_dist):
    # Convert counts to probabilities
    p = np.array(class_dist) / np.sum(class_dist)
    # Filter out zero probabilities to avoid log(0)
    p = p[p > 0]
    
    k = len(class_dist)
    if k <= 1:
        return 0.0 # No imbalance if only 1 class exists
        
    entropy = -np.sum(p * np.log(p))
    max_entropy = np.log(k)
    
    balance_score = entropy / max_entropy
    return 1.0 - balance_score # 0 = perfect balance, 1 = max imbalance

def cv_imbalance(class_dist):
    std_dev = np.std(class_dist)
    mean_val = np.mean(class_dist)
    
    if mean_val == 0:
        return 0.0
        
    return std_dev / mean_val

def max_min_imbalance_ratio(class_dist):
    if np.min(class_dist) == 0:
        return float('inf') # Prevent division by zero
    return np.max(class_dist) / np.min(class_dist)


def fidelity_score(bb_preds, surrogate_preds):
    """
    Computes the fidelity score between the black-box model predictions and the surrogate model predictions.
    Args:
        bb_preds: The black-box model predictions.
        surrogate_preds: The surrogate model predictions.
    Returns:
        The fidelity score (accuracy) between the two sets of predictions.
    """

    return np.sum(surrogate_preds == bb_preds)/len(bb_preds)

def correctness_score(true_labels, surrogate_preds):
    """
    Computes the correctness score between the true labels and the surrogate model predictions.
    Args:
        true_labels: The true labels.
        surrogate_preds: The surrogate model predictions.
    Returns:
        The correctness score (accuracy) between the true labels and the surrogate model predictions.
    """
    
    return np.sum(surrogate_preds == true_labels)/len(true_labels)

def jaccard_similarity(bb_preds, surrogate_preds, n_classes):
    """
    Computes the Jaccard similarity between the black-box model predictions and the surrogate model predictions.
    Args:
        bb_preds: The black-box model predictions.
        surrogate_preds: The surrogate model predictions.
        n_classes: The number of classes in the classification problem.
    Returns:
        The Jaccard similarity score between the two sets of predictions.
    """
    overall_jaccard = np.zeros(n_classes, dtype = float)
    for c in range(n_classes):
        A = (bb_preds == c)
        B = (surrogate_preds == c)
        union = np.logical_or(A, B).sum()
        if union == 0:
            overall_jaccard[c] = 1.0
        else:
            inter = np.logical_and(A, B).sum()
            overall_jaccard[c] = inter/union

    return np.mean(overall_jaccard)



