"""
    Class/Script dedicated to the processes of sampling through the ESS methodology. This module will contain the ESSSampler class, responsible for fitting a DR model to the data, encoding/decoding the dataset, and generating a synthetic dataset through ESS
"""

import numpy as np
from .nn import *
from ess.nn import FaissFlatL2NN
from ess.ess import esa
from decode_ts.utils import load_configs, encode_data
from sklearn.preprocessing import MinMaxScaler
from sklearn_extra.cluster import CLARA, KMedoids

class ESSSampler:

    def __init__(self, X, y, dr_model_name: str = 'sparse_ae', seed: int = 42):
        """
            Args:
                - X (np.ndarray): original feature data
                - y (np.ndarray): original labels
                - bb_model: black-box model to be analysed
                - dr_model_name (str): dimensionality reduction model to be fitted. Options are ['ae', 'vae', 'gru_ae', 'sparse_ae]
        """

        self.configs = load_configs()
        self.X = X
        self.y = y
        if dr_model_name.lower() not in ['ae', 'vae', 'gru_ae', 'sparse_ae']:
            raise ValueError("Invalid DR model. Options are ['ae', 'vae', 'gru_ae', 'sparse_ae']")
        self.dr_model_name = dr_model_name
        self.seed = seed
    
    def _build_dr_method(self, dr_kwargs: dict):
        """
            Function to build the DR model
            Args:
                - dr_model_name (str): dimensionality reduction model to be fitted. Options are ['ae', 'vae', 'gru_ae']
                - dr_kwargs (dict): dictionary of keyword arguments to be passed to the DR model builder function
        """
        if self.dr_model_name.lower() == 'ae':
            return build_ae(input_shape = (self.X.shape[1], ), seed = self.seed, **dr_kwargs)
        elif self.dr_model_name.lower() == 'vae':
            return build_vae(input_shape = (self.X.shape[1], ), seed = self.seed, **dr_kwargs)
        elif self.dr_model_name.lower() == 'gru_ae':
            return build_gru_ae(input_dim = self.X.shape[1], seed = self.seed, **dr_kwargs)
        elif self.dr_model_name.lower() == 'sparse_ae':
            return build_sparse_ae(input_shape = (self.X.shape[1], ), seed = self.seed, **dr_kwargs)
        else:
            raise ValueError("Invalid DR model. Options are ['ae', 'vae', 'gru_ae', 'sparse_ae']")

    def _select_ess_background_samples(self,
                                       latent_samples: np.ndarray,
                                       n_background: int = None,
                                       clara_threshold: int = 3000):
        """
            Function that will apply a KMedoids implementation to select a set of background samples for the ESS methodology, instead of using a random selection of samples.
            Args:
                - latent_samples (np.ndarray): samples in the latent space (encoded space)
                - clara_threshold (int): threshold for the number of samples to use CLARA instead of KMedoids. If the number of samples is greater than this threshold, CLARA will be used.
        """

        latent_samples = np.asarray(latent_samples)

        # Define a max value for the maximum number of background samples
        if n_background is None:
            n_background = min(self.configs.encode_configs.n_background_samples, latent_samples.shape[0])
        else:
            n_background = min(n_background, latent_samples.shape[0])

        n_samples = latent_samples.shape[0]

        # Case where the number of samples in the latent space is equal to the number of background samples, we will return all the samples (because of the previous function)
        if n_samples == n_background:
            return np.arange(n_samples)

        elif latent_samples.shape[0] <= clara_threshold:
            selector = KMedoids(n_clusters = n_background,
                                metric = 'euclidean',
                                method = 'alternate',
                                init = 'k-medoids++',
                                max_iter = 300, 
                                random_state = self.seed)
        else:
            selector = CLARA(n_clusters = n_background,
                             metric = 'euclidean',
                             max_iter = 300, 
                             n_sampling = None,
                             n_sampling_iter = 5,
                             random_state = self.seed)
        selector.fit(latent_samples)
        sample_indices = selector.medoid_indices_

        return sample_indices


    def fit_dr_approach(self,
                        dr_kwargs: dict = None,
                        fit_kwargs: dict = None):
        """
            Function to fit the DR model to the data.
            Args:
                - dr_model_name (str): dimensionality reduction model to be fitted. Options are ['ae', 'vae', 'gru_ae']
                - dr_kwargs (dict): dictionary of keyword arguments to be passed to the DR model builder function
            Returns:
                - dr_model: fitted DR model
                - encoder: encoder part of the DR model (to be used for encoding the data)
                - decoder: decoder part of the DR model (to be used for decoding the data)
                - history: training history of the DR model

        """
        if dr_kwargs is None:
            dr_kwargs = dict()
        if fit_kwargs is None:
            fit_kwargs = dict(epochs = int(self.configs.encode_configs.fit_configs.epochs), 
                              batch_size = int(self.configs.encode_configs.fit_configs.batch_size), 
                              validation_split = float(self.configs.encode_configs.fit_configs.validation_split))
        else:
            pass
        # Always a callback default!!!
        fit_kwargs['callbacks'] = [tf.keras.callbacks.EarlyStopping(monitor = self.configs.encode_configs.fit_configs.callbacks.early_stopping.monitor,
                                                                    patience = int(self.configs.encode_configs.fit_configs.callbacks.early_stopping.patience),
                                                                    mode = self.configs.encode_configs.fit_configs.callbacks.early_stopping.mode,
                                                                    restore_best_weights = self.configs.encode_configs.fit_configs.callbacks.early_stopping.restore_best_weights)]

        # Choose the model to be built
        dr_model, self.encoder, self.decoder = self._build_dr_method(dr_kwargs)

        # Fit the model
        if self.dr_model_name.lower() in ['ae', 'gru_ae', 'sparse_ae']:
            history = dr_model.fit(self.X, self.X, **fit_kwargs)
        else:
            history = dr_model.fit(self.X, **fit_kwargs)
    
        # Storing the information of the DR model and its history
        return dr_model, self.encoder, self.decoder, history

    def generate_synth_samples(self,
                               X = None, 
                               background_method: str = 'kmedoid',
                               n_samples: int = 1000, 
                               n_background_samples: int = 500,
                               seed: int = 42):
        """
            Auxiliary function that will allow us to generate a synthetic training dataset through ESS methodology
            Args:
                - X (np.ndarray): original feature data. If None, it will use the original data used for fitting the DR model
                - background_method (str): method to be used for selecting the background samples. Options are ['kmedoid', 'random']. If the number of samples is greater than a threshold, CLARA will be used instead of KMedoids
                - n_samples (int): number of samples to be generated for the synthetic dataset
                - n_background_samples (int): number of original samples to be used for the ESS generation (we will sample these from the original training set)
                - seed (int): random seed for reproducibility
            Returns:
                - synth_samples (np.ndarray): synthetic samples generated through ESS, in the encoded space
                - admissible_indices (np.ndarray): indices of the admissible samples in the original dataset
                - init_indices (np.ndarray): indices of the initial samples used for the ESS generation in the original dataset
        """
    

        # Encode the original data
        if X is None:
            encoded_X = encode_data(self.encoder, self.X)   
        else:
            encoded_X = encode_data(self.encoder, X)

        # Local standardisation of the encoded data 
        scaler = MinMaxScaler()
        encoded_X_scaled = scaler.fit_transform(encoded_X)

        # Synthetic dataset generation
        sampler = FaissFlatL2NN(dimension = encoded_X_scaled.shape[1], seed = seed if seed is not None else self.seed)
        # Cleaning to avoid some outliers
        feature_bounds = np.quantile(encoded_X_scaled, [0.01, 0.99], axis = 0).T

        # Choosing a set of original samples
        admissible_indices = np.where(np.all((encoded_X_scaled >= feature_bounds[:, 0]) & (encoded_X_scaled <= feature_bounds[:, 1]), axis = 1))[0]
        admissible_samples = encoded_X_scaled[admissible_indices]
        # Choosing the initial samples for the ESS generation
        n_background_samples = min(int(0.05*n_samples), len(admissible_samples))
        if background_method == 'kmedoid':
            back_indices = self._select_ess_background_samples(latent_samples = admissible_samples,
                                                               n_background = n_background_samples)
        else:
            rng = np.random.default_rng(seed if seed is not None else self.seed)
            back_indices = rng.choice(np.arange(len(admissible_samples)), size = n_background_samples, replace = False)
        init_samples_scaled = admissible_samples[back_indices]

        self.encoded_synth_samples = esa(
            samples = init_samples_scaled,
            bounds = feature_bounds,
            n = n_samples,
            nn_instance = sampler,
            seed = seed if seed is not None else self.seed)
        
        # Back to the original dimension
        self.encoded_synth_samples = scaler.inverse_transform(self.encoded_synth_samples)

        return self.encoded_synth_samples, admissible_indices, back_indices


