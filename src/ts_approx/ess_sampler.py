"""
    Class/Script dedicated to the processes of sampling through the ESS methodology. This module will contain the ESSSampler class, responsible for fitting a DR model to the data, encoding/decoding the dataset, and generating a synthetic dataset through ESS
"""

import numpy as np
from .nn import *
from ess.nn import FaissFlatL2NN
from ess.ess import esa
from ts_approx.utils import load_configs, encode_data
from sklearn.preprocessing import MinMaxScaler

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


    def encode_data(self, 
                    X = None):
        """
            Function to encode the data using the encoder part of the DR model
            Args:
                - encoder: encoder part of the DR model (to be used for encoding the data)
                - dr_model_name (str): dimensionality reduction model to be fitted. Options are ['ae', 'vae', 'gru_ae']. It is important, because the vae encoder output is different from the other two models
                - X (np.ndarray): data to be encoded. If None, it will encode the original data used for fitting the DR model
        """
        
        if X is None:
            X = self.X

        if self.dr_model_name.lower() in ['ae', 'gru_ae', 'sparse_ae']:
            return self.encoder.predict(X)
        else:
            return self.encoder.predict(X)[-1]

    def decode_data(self,
                    encoded_X):
        """
            Function to decode the data using the decoder part of the DR model
            Args:
                - decoder: decoder part of the DR model (to be used for decoding the data)
                - encoded_X (np.ndarray): data to be decoded
        """
        return self.decoder.predict(encoded_X)


    def generate_synth_samples(self,
                               X = None, 
                               n_samples: int = 1000, 
                               n_original_samples: int = 20, 
                               seed: int = 42):
        """
            Auxiliary function that will allow us to generate a synthetic training dataset through ESS methodology
            Args:
                - X (np.ndarray): original feature data. If None, it will use the original data used for fitting the DR model
                - decoder: decoder part of the DR model (to be used for decoding the data)
                - n_samples (int): number of samples to be generated for the synthetic dataset
                - n_original_samples (int): number of original samples to be used for the ESS generation (we will sample these from the original training set)
                - seed (int): random seed for reproducibility
            Returns:
                - synth_samples (np.ndarray): synthetic samples generated through ESS, in the encoded space
                - synth_labels (np.ndarray): labels of the synthetic samples, obtained by labelling them through the black-box model after decoding them back to the original feature space
                - init_indices (np.ndarray): indices of the original samples used for the ESS generation (these are indices of the original training set, not of the encoded one)
        """
        
        # Random number generator for reproducibility
        rng = np.random.default_rng(seed)

        # Encode the original data
        if X is None:
            encoded_X = encode_data(self.encoder, self.X)
        else:
            encoded_X = encode_data(self.encoder, X)

        # Local standardisation of the encoded data 
        scaler = MinMaxScaler()
        encoded_X_scaled = scaler.fit_transform(encoded_X)

        # Synthetic dataset generation
        sampler = FaissFlatL2NN(dimension = encoded_X_scaled.shape[1], seed = seed)
        # Cleaning to avoid some outliers
        feature_bounds = np.quantile(encoded_X_scaled, [0.01, 0.99], axis = 0).T

        # Choosing a set of original samples
        admissible_indices = np.where(np.all((encoded_X_scaled >= feature_bounds[:, 0]) & (encoded_X_scaled <= feature_bounds[:, 1]), axis = 1))[0]
        selected_init_indices = rng.choice(admissible_indices, size=n_original_samples, replace=False)
        init_samples_scaled = encoded_X_scaled[selected_init_indices]

        self.encoded_synth_samples = esa(
            samples = init_samples_scaled,
            bounds = feature_bounds,
            n = n_samples,
            nn_instance = sampler)
        
        # Back to the original dimension
        self.encoded_synth_samples = scaler.inverse_transform(self.encoded_synth_samples)

        return self.encoded_synth_samples, selected_init_indices


    # def generate_synth_dataset(self,
    #                            X = None, 
    #                            n_samples: int = 1000, 
    #                            n_original_samples: int = 20, 
    #                            seed: int = 42):
    #     """
    #         Auxiliary function that will allow us to generate a synthetic training dataset through ESS methodology
    #         Args:
    #             - X (np.ndarray): original feature data. If None, it will use the original data used for fitting the DR model
    #             - decoder: decoder part of the DR model (to be used for decoding the data)
    #             - n_samples (int): number of samples to be generated for the synthetic dataset
    #             - n_original_samples (int): number of original samples to be used for the ESS generation (we will sample these from the original training set)
    #             - seed (int): random seed for reproducibility
    #         Returns:
    #             - synth_samples (np.ndarray): synthetic samples generated through ESS, in the encoded space
    #             - synth_labels (np.ndarray): labels of the synthetic samples, obtained by labelling them through the black-box model after decoding them back to the original feature space
    #             - init_indices (np.ndarray): indices of the original samples used for the ESS generation (these are indices of the original training set, not of the encoded one)
    #     """
        
    #     # Random number generator for reproducibility
    #     rng = np.random.default_rng(seed)

    #     # Encode the original data
    #     if X is None:
    #         encoded_X = encode_data(self.encoder, self.X)
    #     else:
    #         encoded_X = encode_data(self.encoder, X)

    #     # Choosing a set of original samples
    #     init_indices = rng.choice(int(encoded_X.shape[0]), size = int(n_original_samples), replace = False)
    #     init_samples = encoded_X[init_indices]

    #     # Synthetic dataset generation
    #     sampler = FaissFlatL2NN(dimension = encoded_X.shape[1], seed = seed)
    #     feature_bounds = np.vstack((np.min(encoded_X, axis = 0), np.max(encoded_X, axis = 0))).T
    #     # feature_bounds = np.quantile(encoded_X, [0.01, 0.99], axis = 0).T
    #     self.encoded_synth_samples = esa(
    #         samples = init_samples,
    #         bounds = feature_bounds,
    #         n = n_samples,
    #         nn_instance = sampler)
        
    #     # Labelling with our black-box model
    #     self.synth_labels = self.bb_model.predict(decode_data(self.decoder, self.encoded_synth_samples))

    #     return self.encoded_synth_samples, self.synth_labels, init_indices
