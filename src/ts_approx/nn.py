"""
    Methods for neural network based dimensionality reduction, including autoencoders and variational autoencoders.
"""

import numpy as np
import pandas as pd
import os
# Neural networks and DL 
import keras
import keras.backend as K
from keras import layers, models, regularizers, callbacks, activations, optimizers, losses, initializers
import tensorflow as tf


#####################################
############ AUTOENCODER ############
#####################################

def build_ae(input_shape,
            hidden_layers: list = [64, 32],
            latent_dim: int = 8,
            activation: str = 'relu',
            dropout_rate: float = 0.0,
            l1_reg: float = 0.0,
            l2_reg: float = 0.001,
            lr: float = 0.001,
            seed: int = 42
            ):
    
    keras.utils.set_random_seed(seed)
    init = initializers.HeNormal(seed = seed)
    
    inputs = layers.Input(shape = input_shape)
    x = inputs

    # Encoder hidden layers
    for i, units in enumerate(hidden_layers):
        x = layers.Dense(units, activation = activation, kernel_initializer = init, kernel_regularizer = regularizers.l2(l2_reg) if l2_reg > 0 else None, name = f'encoder_dense_{i}')(x)
        if dropout_rate > 0:
            x = layers.Dropout(dropout_rate, name = f'encoder_dropout_{i}')(x)
    # Latent space
    latent_space = layers.Dense(latent_dim, activation = 'linear', name = 'latent_space')(x)
    # Decoder hidden layers
    for i, units in enumerate(reversed(hidden_layers)):
        x = layers.Dense(units, activation = activation, kernel_initializer = init, kernel_regularizer = regularizers.l2(l2_reg) if l2_reg > 0 else None, name = f'decoder_dense_{i}')(latent_space if i == 0 else x)
    # Output
    output = layers.Dense(input_shape[0], activation = 'linear', name = 'output')(x)

    # Models
    encoder = models.Model(inputs = inputs, outputs = latent_space)
    decoder = models.Model(inputs = latent_space, outputs = output)
    autoencoder = models.Model(inputs = inputs, outputs = output)

    autoencoder.compile(optimizer = optimizers.Adam(learning_rate = lr), loss = losses.MeanSquaredError())

    autoencoder.summary()

    return autoencoder, encoder, decoder


#####################################
############# SPARSE AE #############
#####################################

# This function should build either a normal or a sparse autoencoder
def build_sparse_ae(input_shape,
            hidden_layers: list = [64, 32],
            latent_dim: int = 8,
            activation: str = 'relu',
            l1_reg: float = 0.0001,
            l2_reg: float = 0.001,
            dropout_rate: float = 0,
            lr: float = 0.001,
            seed: int = 42
            ):

    keras.utils.set_random_seed(seed)
    init = initializers.HeNormal(seed = seed)
    
    inputs = layers.Input(shape = input_shape)
    x = inputs

    # Encoder hidden layers
    for i, units in enumerate(hidden_layers):
        x = layers.Dense(units, activation = activation, kernel_initializer = init, kernel_regularizer = regularizers.l2(l2_reg) if l2_reg > 0 else None, name = f'encoder_dense_{i}')(x)
        if dropout_rate > 0:
            x = layers.Dropout(dropout_rate, name = f'encoder_dropout_{i}')(x)
    # Latent space
    latent_space = layers.Dense(latent_dim, activation = 'linear', kernel_initializer = init, activity_regularizer = regularizers.l1(l1_reg) if l1_reg > 0 else None, name = 'latent_space')(x)
    # Decoder hidden layers
    for i, units in enumerate(reversed(hidden_layers)):
        x = layers.Dense(units, activation = activation, kernel_initializer = init, kernel_regularizer = regularizers.l2(l2_reg) if l2_reg > 0 else None, name = f'decoder_dense_{i}')(latent_space if i == 0 else x)
    # Output
    output = layers.Dense(input_shape[0], activation = 'linear', name = 'output')(x)

    # Models
    encoder = models.Model(inputs = inputs, outputs = latent_space)
    decoder = models.Model(inputs = latent_space, outputs = output)
    autoencoder = models.Model(inputs = inputs, outputs = output)

    autoencoder.compile(optimizer = optimizers.Adam(learning_rate = lr), loss = losses.MeanSquaredError())

    autoencoder.summary()

    return autoencoder, encoder, decoder

# NOTE: using L1 regularization in each layer means the autoencoder is adding a penalty to the loss function automatically!!!


#########################################
############ GRU-AUTOENCODER ############
#########################################

def build_gru_ae(
            input_dim,
            gru_units: int = 16,
            hidden_layers: list = [32, 16],
            latent_dim: int = 4,
            activation: str = 'relu',
            dropout_rate: float = 0,
            l1_reg: float = 0.0,
            l2_reg: float = 0.001,
            lr: float = 0.001,
            seed: int = 42,
):
    
    keras.utils.set_random_seed(seed)
    init = initializers.HeNormal(seed = seed)
    
    inputs = layers.Input(shape = (input_dim, 1)) # NOTE: input shape for GRU should be (timesteps, features)
    x = inputs

    # GRU layers
    x = layers.GRU(gru_units, activation = activation, kernel_initializer = init, kernel_regularizer = regularizers.l2(l2_reg) if l2_reg > 0 else None, return_sequences = True, name = 'gru_layer')(x)
    x = layers.GRU(gru_units, activation = activation, kernel_initializer = init, kernel_regularizer = regularizers.l2(l2_reg) if l2_reg > 0 else None, return_sequences = False, name = 'gru_layer_2')(x)

    # Encoder hidden layers
    for i, units in enumerate(hidden_layers):
        x = layers.Dense(units, activation = activation, kernel_initializer = init, kernel_regularizer = regularizers.l2(l2_reg) if l2_reg > 0 else None, name = f'encoder_dense_{i}')(x)
        if dropout_rate > 0:
            x = layers.Dropout(dropout_rate, name = f'encoder_dropout_{i}')(x)
    # Latent space
    latent_space = layers.Dense(latent_dim, activation = 'linear', name = 'latent_space')(x)
    # Decoder hidden layers
    for i, units in enumerate(reversed(hidden_layers)):
        x = layers.Dense(units, activation = activation, kernel_initializer = init, kernel_regularizer = regularizers.l2(l2_reg) if l2_reg > 0 else None, name = f'decoder_dense_{i}')(latent_space if i == 0 else x)
    # Output
    output = layers.Dense(input_dim, activation = 'linear', name = 'output')(x)

    # Models
    encoder = models.Model(inputs = inputs, outputs = latent_space)
    decoder = models.Model(inputs = latent_space, outputs = output)
    autoencoder = models.Model(inputs = inputs, outputs = output)

    autoencoder.compile(optimizer = optimizers.Adam(learning_rate = lr), loss = losses.Huber())

    autoencoder.summary()

    return autoencoder, encoder, decoder


########################################
############ VARIATIONAL AE ############
########################################

# NOTE: ChatGPT code for VAE

class Sampling(layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs

        batch_size = tf.shape(z_mean)[0]
        latent_dim = tf.shape(z_mean)[1]

        epsilon = tf.random.normal(shape=(batch_size, latent_dim))

        return z_mean + tf.exp(0.5 * z_log_var) * epsilon
    
class VAE(models.Model):
    def __init__(self, encoder, decoder, beta=1.0, **kwargs):
        super().__init__(**kwargs)

        self.encoder = encoder
        self.decoder = decoder
        self.beta = beta

        self.total_loss_tracker = tf.keras.metrics.Mean(name="loss")
        self.reconstruction_loss_tracker = tf.keras.metrics.Mean(name="reconstruction_loss")
        self.kl_loss_tracker = tf.keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.reconstruction_loss_tracker,
            self.kl_loss_tracker,
        ]

    def compute_losses(self, data):
        z_mean, z_log_var, z = self.encoder(data)
        reconstruction = self.decoder(z)

        squared_error = tf.square(data - reconstruction)
        reduction_axes = tf.range(1, tf.rank(squared_error))

        reconstruction_loss = tf.reduce_mean(
            tf.reduce_sum(squared_error, axis=reduction_axes)
        )

        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(
                1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var),
                axis=1
            )
        )

        total_loss = reconstruction_loss + self.beta * kl_loss

        return total_loss, reconstruction_loss, kl_loss

    def train_step(self, data):
        if isinstance(data, tuple):
            data = data[0]

        with tf.GradientTape() as tape:
            total_loss, reconstruction_loss, kl_loss = self.compute_losses(data)

        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))

        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)

        return {
            "total_loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }

    def test_step(self, data):
        if isinstance(data, tuple):
            data = data[0]

        total_loss, reconstruction_loss, kl_loss = self.compute_losses(data)

        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)

        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }

    def call(self, inputs):
        z_mean, z_log_var, z = self.encoder(inputs)
        return self.decoder(z)
    

def build_vae(input_shape,
            hidden_layers: list = [64, 32],
            latent_dim: int = 8,
            activation: str = 'relu',
            dropout_rate: float = 0,
            l2_reg: float = 0.001,  
            lr: float = 0.001,
            seed: int = 42,
            beta = 1.0, # NOTE: weight for KL divergence
            ):
    
    keras.utils.set_random_seed(seed)
    init = initializers.HeNormal(seed = seed)
    
    encoder_inputs = layers.Input(shape = input_shape)
    x = encoder_inputs

    # Encoder hidden layers
    for i, units in enumerate(hidden_layers):
        x = layers.Dense(units, activation = activation, kernel_initializer = init, kernel_regularizer = regularizers.l2(l2_reg) if l2_reg > 0 else None, name = f'encoder_dense_{i}')(x)
        if dropout_rate > 0:
            x = layers.Dropout(dropout_rate, name = f'encoder_dropout_{i}')(x)
    # Encoder latent representation
    z_mean = layers.Dense(latent_dim, name = "z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name = "z_log_var")(x)
    z = Sampling()([z_mean, z_log_var])
    # Encoder model
    encoder = models.Model(
        encoder_inputs,
        [z_mean, z_log_var, z],
        name = "vae_encoder"
    )

    # Decoder
    decoder_inputs = layers.Input(shape=(latent_dim,))
    x = decoder_inputs
    # Decoder hidden layers
    for i, units in enumerate(reversed(hidden_layers)):
        x = layers.Dense(units, activation = activation, kernel_initializer = init, kernel_regularizer = regularizers.l2(l2_reg) if l2_reg > 0 else None, name = f'decoder_dense_{i}')(x)
    # Decoder outputs
    decoder_outputs = layers.Dense(input_shape[0], activation = 'linear', name = 'decoder_output')(x)
    # Decoder model
    decoder = models.Model(
        decoder_inputs,
        decoder_outputs,
        name = "vae_decoder"
    )

    # VAE model
    vae = VAE(encoder, decoder, beta=beta, name = "dense_vae")

    vae.compile(
        optimizer = optimizers.Adam(learning_rate = lr)
    )

    return vae, encoder, decoder