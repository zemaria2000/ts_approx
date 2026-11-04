"""
    Class for optuna autoencoder optimisation
"""

from itertools import combinations

import numpy as np
import os
import pandas as pd
import yaml
from munch import Munch
from sklearn import metrics
import optuna
from ..utils import load_configs, make_serializable, load_processed_data, set_global_seed
from ..nn import build_sparse_ae
from keras import callbacks
import keras
import ast
import warnings
warnings.filterwarnings("ignore", module="sklearn")
import logging

# Early stopping callback for optuna studies
class EarlyStoppingCallback:
    def __init__(self, patience: int = 20):
        self.patience = patience
        self.best_value = None
        self.counter = 0

    def __call__(self, study, trial):
        current_best = study.best_value

        # First trial initializes best_value
        if self.best_value is None:
            self.best_value = current_best
            return

        # If improvement -> reset counter
        if study.direction == optuna.study.StudyDirection.MINIMIZE:
            improved = current_best < self.best_value
        else:
            improved = current_best > self.best_value

        if improved:
            self.best_value = current_best
            self.counter = 0
        else:
            self.counter += 1

        # Stop if no improvement for "patience" trials
        if self.counter >= self.patience:
            print(f"Early stopping: no improvement in {self.patience} consecutive trials.")
            study.stop()


class AEOpt:

    def __init__(self, 
                 dataset_name: str,
                 seed: int,
                 obj_function: str = 'mean_squared_error',
                 opt_direction: str = 'minimize',
                 logger = None,
                 **fit_kwargs):
        """  
            Args:
                - model_name (str): name of the baseline model to be optimised
                - dataset_name (str): name of the dataset being used
                - obj_function (str): objective function name compatible with those available in sklearn.metrics. For now, only ['mean_squared_error', 'mean_absolute_error'] are accepted
                - opt_direction (str): the direction for optimisation. Depending on the metric, we should be careful in defining it (minimize vs maximize)
                - fit_kwargs: additional kwargs for the fitting process
        """
        self.configs = load_configs()
        self.seed = seed
        set_global_seed(self.seed)
        data_path = self.configs.folders.data
        self.ds_name = dataset_name
        self.logger = logger if logger is not None else logging.getLogger(__name__)

        # Load the data
        _, _, self.optX, _, self.testX, _ = load_processed_data(ds_name = self.ds_name,
                                                                seed = self.seed, 
                                                                processed_data_path = self.configs.folders.data)

        # Obtain the objective function, that should be compatible to sklearn
        if obj_function is not None:
            self.obj_function_name = obj_function.strip().lower().replace(" ", "_") # NOTE: Check the compatible name in https://scikit-learn.org/stable/modules/model_evaluation.html
        else:
            self.obj_function_name = 'mean_squared_error'
        self.obj_function = getattr(metrics, self.obj_function_name)
        self.opt_direction = opt_direction

        self.fit_kwargs = fit_kwargs

        # Defining the valid combinations of hidden layers for the autoencoder
        self._define_hidden_layer_combinations()

    # Callback for logging purposes
    def log_trial(self, study, trial):
        if trial.state == optuna.trial.TrialState.COMPLETE:
            self.logger.debug(
                f"Trial {trial.number} completed | "
                f"Value: {trial.value:.6f} | Best: {study.best_value:.6f}"
            )
        else:
            self.logger.warning(
                f"Trial {trial.number} ended with state: {trial.state.name}"
            )


    def _define_hidden_layer_combinations(self):  
        """
            Function to dynamically define the valid combinations of hidden layers of the autoencoder, without making architectures that are excessively large/unrealistic
        """
        n_inputs = self.optX.shape[1]
        # Heuristic: maximum width approximately twice the encoded input size.
        # Keep at least 32 available, and cap at 256.
        max_width = int(2 ** np.ceil(np.log2(max(32, 2 * n_inputs))))
        max_width = min(max_width, 256)
        hidden_layer_choices = [
            width
            for width in [8, 16, 32, 64, 128, 256]
            if width <= max_width
        ]
        # Architectures with 1–3 strictly decreasing hidden layers.
        self.valid_combinations_hidden = [
            tuple(reversed(combo))
            for depth in range(1, 4)
            for combo in combinations(hidden_layer_choices, depth)
        ]

    def generate_hyperparams(self, trial):
        # NOTE: generating the hyperparameters for our Autoencoder model!
        
        # Number of encoder hidden layers
        selected_combo_hidden_str = trial.suggest_categorical(
            "hidden_layers",
            [str(combo) for combo in self.valid_combinations_hidden],
        )
        hidden_layers = list(ast.literal_eval(selected_combo_hidden_str))
        # Latent dimension should be smaller than the last encoder layer
        latent_dim = 5
        trial.set_user_attr("latent_dim", latent_dim)
        # Activation function
        activation = trial.suggest_categorical("activation", ["leaky_relu", "elu", "silu", "tanh"])
        # Dropout
        dropout_rate = trial.suggest_float("dropout_rate", 0.0, 0.2, step = 0.05)
        # Regularisation
        l2_reg = trial.suggest_categorical("l2_reg", [1e-7, 1e-6, 1e-5, 1e-4])
        # Learning rate
        lr = trial.suggest_categorical("lr", [1e-4, 5e-4, 1e-3])

        return {
            "hidden_layers": hidden_layers,
            "latent_dim": int(latent_dim),
            "activation": str(activation),
            "dropout_rate": float(dropout_rate),
            "l2_reg": float(l2_reg),
            "lr": float(lr),
            "seed": int(self.seed)
        }


    ##########################################################################
    #################### REMAINING OPTIMISATION FUNCTIONS ####################
    ##########################################################################

    def objective(self, trial):
        """
            Objective function to evaluate our optimisation attempt
        """
        hyperparams = self.generate_hyperparams(trial)
        self.logger.debug(f"Trial {trial.number} hyperparameters: {hyperparams}")
        
        # Fitting the model with the current hyperparams
        try:
            model, _, _ = build_sparse_ae(input_shape = (self.optX.shape[1], ), **hyperparams)
            if self.optX.shape[0] < 100:
                batch_size = trial.suggest_categorical("batch_size", [8])
            elif self.optX.shape[0] < 500:
                batch_size = trial.suggest_categorical("batch_size", [16, 32])
            else:
                batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
            model.fit(self.optX, 
                      self.optX, 
                      batch_size = batch_size, 
                      epochs = self.fit_kwargs.get('epochs', int(self.configs.ae_opt_configs.epochs)),
                      verbose = 0, 
                      validation_split = self.fit_kwargs.get('validation_split', float(self.configs.ae_opt_configs.validation_split)),
                      callbacks = [callbacks.EarlyStopping(monitor = 'val_loss', 
                                                           patience = self.fit_kwargs.get('patience', int(self.configs.ae_opt_configs.patience) if hasattr(self.configs.ae_opt_configs, 'patience') else 10),
                                                           restore_best_weights = True)])
            # Evaluating the predictions
            preds = model.predict(self.testX)
            score = self.obj_function(self.testX, preds)
            keras.backend.clear_session()
            if trial.should_prune():
                raise optuna.TrialPruned()
            del model
        except optuna.TrialPruned:
            del model
            keras.backend.clear_session()
            raise
        except Exception as e:
            trial.set_user_attr("error", str(e))
            del model
            keras.backend.clear_session()
            return -1e-8 if self.opt_direction == "maximize" else 1e8

        keras.backend.clear_session()
        
        return np.mean(score)
        
    def run_optimisation(self, **kwargs):
        """  
            Running the optimisation through optuna
        """
        
        self.study = optuna.create_study(direction = self.opt_direction, 
                                         sampler = optuna.samplers.TPESampler(seed = self.configs.general_configs.seed, warn_independent_sampling = False),
                                         pruner = optuna.pruners.MedianPruner(n_startup_trials = 10, n_warmup_steps = 5, interval_steps = 10),
                                         load_if_exists = False)
        self.study.optimize(self.objective, 
                            n_trials = kwargs.get('n_trials', 500),
                            n_jobs = 1, 
                            callbacks = [EarlyStoppingCallback(patience = 50), self.log_trial])


    def store_opt_results(self, store_params: bool = True):
        """
            Store the results from the optimisation process, based on the optuna study
            Args:
                - opt_name: name of the folder used to store information regarding the optimisation. It is recommended, for instance, that we give the name of the dataset to the folder, for instance
                - store_params: Flag that enables storage, in a yaml file, of the optimised hyperparams for the DECODE model + additional info
        """

        # Creating a dataframe with results
        df = pd.DataFrame()
        # Other important params
        other_params = {'obj_function': self.obj_function_name, 'opt_direction': self.opt_direction}
        for i, trial in enumerate(self.study.trials):
            df = pd.concat([df, pd.concat([pd.DataFrame(trial.params, index = [i]), pd.DataFrame([trial.user_attrs], index = [i]), pd.DataFrame(other_params, index = [i]), pd.DataFrame({'test_score': trial.value}, index = [i])], axis = 1)], axis = 0)
        cols_to_delete = [col for col in df.columns if 'aux' in col]
        df.drop(columns = cols_to_delete, inplace = True)
        df = df.sort_values(by = 'test_score', ascending = False if self.opt_direction == 'maximize' else True)
        df.reset_index(drop = False, inplace = True)
        df.rename(columns = {'index': 'trial_no'}, inplace = True)

        # Storing the df in the specific folder
        target_folder_name = os.path.join(self.configs.folders.optimisations, 'autoencoders', self.ds_name, f"seed_{self.seed}")
        os.makedirs(target_folder_name, exist_ok = True)
        df.to_csv(os.path.join(target_folder_name, 'opt_results.csv'))

        # Storing the yaml with main information
        if store_params:
            store_hyperparams = Munch()
            store_hyperparams.dataset_name = self.ds_name
            store_hyperparams.final_res = np.round(df.loc[0, 'test_score'], 3)
            store_hyperparams.opt_metric = str(self.obj_function_name)
            # Storing the best hyperparams (with some cleaning to avoid auxiliary optimisation params)
            params_keys = self.study.best_trial.params.keys()
            study_best_params = self.study.best_trial.params 
            user_attrs = self.study.best_trial.user_attrs
            study_best_params.update(user_attrs)
            for key in list(params_keys):
                if 'aux' in key:
                    del study_best_params[key]
            store_hyperparams.hyperparams = Munch(study_best_params)   
            if 'error' in store_hyperparams.hyperparams:
                del store_hyperparams.hyperparams['error']     
            # Changing the hidden layers from tuple to list for better readibility
            if 'hidden_layers' in store_hyperparams.hyperparams:
                hidden_layers = store_hyperparams.hyperparams['hidden_layers']
                new_hidden_layers = list(ast.literal_eval(hidden_layers))
                store_hyperparams.hyperparams['hidden_layers'] = new_hidden_layers
            store_hyperparams_dict = store_hyperparams.toDict()
            store_hyperparams_dict = make_serializable(store_hyperparams_dict)
            with open(os.path.join(target_folder_name, "hyperparams.yaml"), "w") as f:
                yaml.safe_dump(store_hyperparams_dict, f, sort_keys = False)
