"""
    Functions to generate the expanded sets using Sobol and ESS sampling strategies
"""


import numpy as np
# from ess.nn import FaissFlatL2NN
from ess.ess import esa, ToroidalNN
from ess.samplers import LHCSampler
from decode_ts.utils import load_configs, encode_data, load_processed_data
from sklearn.preprocessing import MinMaxScaler
from sklearn_extra.cluster import CLARA, KMedoids
import os
from keras.models import load_model
from scipy.stats import qmc

def select_ess_background_samples(samples: np.ndarray,
                                n_background: int,
                                background_method: str = 'kmedoid',
                                clara_threshold: int = 3000,
                                seed: int = 127):
    """
        Function that will apply a KMedoids implementation to select a set of background samples for the ESS methodology, instead of using a random selection of samples.
        Args:
            - samples (np.ndarray): samples in search space. These just need to be in their original space
            - clara_threshold (int): threshold for the number of samples to use CLARA instead of KMedoids. If the number of samples is greater than this threshold, CLARA will be used.
    """

    samples = np.asarray(samples)

    # Define a max value for the maximum number of background samples
    n_background = min(n_background, samples.shape[0])
    n_samples = samples.shape[0]

    # Case where the number of samples search space is equal to the number of background samples, we will return all the samples (because of the previous function)
    if n_samples == n_background:
        return np.arange(n_samples)

    if background_method == 'kmedoid':
        if samples.shape[0] <= clara_threshold:
            selector = KMedoids(n_clusters = n_background,
                                metric = 'euclidean',
                                method = 'alternate',
                                init = 'k-medoids++',
                                max_iter = 300, 
                                random_state = seed)
        else:
            selector = CLARA(n_clusters = n_background,
                                metric = 'euclidean',
                                max_iter = 300, 
                                n_sampling = None,
                                n_sampling_iter = 5,
                                random_state = seed)
        selector.fit(samples)
        sample_indices = selector.medoid_indices_

        return sample_indices

    elif background_method == 'random':
        rng = np.random.default_rng(seed)
        sample_indices = rng.choice(np.arange(len(samples)), size = n_background, replace = False)
        
        return sample_indices


def ess_sampling(encoded_X: np.ndarray,
                 n_background_samples: int = 1000,
                 background_method: str = 'kmedoid',
                 n_samples: int = None, 
                 seed: int = 127,
                 **ess_kwargs
    ):
        """
            Function that will apply the ESS sampling procedure to generate synthetic samples for the DECODE model.
            Args:
                - encoded_X (np.ndarray): original sample space in the encoded domain
                - n_background_samples (int): number of background samples to be used in the ESS procedure
                - background_method (str): method to use for selecting background samples
                - n_samples (int): number of samples to be generated
                - seed (int): random seed for reproducibility

        """

        # MinMaxScaler to scale the samples to the 0-1 range, easier for the ESS procedure
        scaler = MinMaxScaler()
        minmax_X = scaler.fit_transform(encoded_X)
        # Cleaning to avoid some outliers
        feature_bounds = np.quantile(minmax_X, [0.01, 0.99], axis = 0).T

        # Choosing a set of original samples
        admissible_indices = np.where(np.all((minmax_X >= feature_bounds[:, 0]) & (minmax_X <= feature_bounds[:, 1]), axis = 1))[0]
        admissible_samples = minmax_X[admissible_indices]
        back_indices = select_ess_background_samples(samples = admissible_samples,
                                                n_background = n_background_samples,
                                                background_method = background_method,
                                                seed = seed)
        back_minmax = admissible_samples[back_indices]
        
        # applying the ESS sampling procedure
        index = ToroidalNN(seed = seed, backend = 'rust')
        sampler = LHCSampler(random_state = seed)
        min_max_ess_samples = esa(
             samples = back_minmax,
             bounds = feature_bounds,
             n = n_samples,
             metric = ess_kwargs.get('metric', 'gaussian'),
             search_mode = ess_kwargs.get('search_mode', 'k_nn'),
             epochs = ess_kwargs.get('epochs', 1024),
             batch_size = ess_kwargs.get('batch_size', None),
             init_pool = ess_kwargs.get('init_pool', 1),
             tol = ess_kwargs.get('tol', 1e-2),
             init_sampler = sampler,
             index = index,
             seed = seed
        )

        ess_samples = scaler.inverse_transform(min_max_ess_samples)

        return ess_samples, admissible_indices[back_indices]   # NOTE: in the encoded domain still!!


def sobol_sampling(encoded_X: np.array,
                n_samples: int = 20000,
                seed: int = 17,
                ):

    # NOTE: I'll mostly try to emulate the process conducted by the ESS sampling

    # Random seed for reproducibility
    rng = np.random.default_rng(seed)

    # Standardise the encoded data
    scaler = MinMaxScaler()
    minmax_X = scaler.fit_transform(encoded_X)
    feature_bounds = np.quantile(minmax_X, [0.01, 0.99], axis = 0).T

    # Sobol sampling
    sobol_samples = qmc.Sobol(d = minmax_X.shape[1], scramble = True, optimization = 'random-cd', rng = rng).random(n = n_samples)
    sobol_samples = qmc.scale(sobol_samples, feature_bounds[:, 0], feature_bounds[:, 1] + 1e-8)

    # Re-scale the samples back to the original encoded space
    sobol_samples = scaler.inverse_transform(sobol_samples)

    return sobol_samples     # NOTE: in the encoded domain