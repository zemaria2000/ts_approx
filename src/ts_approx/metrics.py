"""
    Script with different metrics to evaluate the results
"""

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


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

#################################################

# Symmetric Mean Absolute Percentage Error (SMAPE)
def smape(y_true, y_pred, epsilon=1e-8):
    
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    numerator = 2 * np.abs(y_true - y_pred)
    denominator = np.abs(y_true) + np.abs(y_pred)

    smape_values = numerator / np.maximum(denominator, epsilon) * 100

    if y_true.ndim == 1:
        return np.mean(smape_values)

    return np.mean(np.mean(smape_values, axis=1))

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






