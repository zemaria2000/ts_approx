"""
    Optimisation script for the dimensionality reduction approach - autoencoder (for now I am going to focus on the "normal" autoencoder)
"""

# SAMPLE CODE TO BE ADAPTED!!!!

import numpy as np
import os
import pandas as pd
from datetime import datetime
from sklearn.model_selection import train_test_split
import yaml
from munch import Munch
from sklearn import metrics
from sklearn.preprocessing import LabelEncoder
import optuna
optuna.logging.set_verbosity(optuna.logging.INFO)
from ts_approx.utils import load_configs, make_serializable
from ts_approx.nn import build_sparse_ae
from keras import callbacks
import keras
import ast

import warnings
warnings.filterwarnings("ignore", module="sklearn")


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


class OptimiseModel:

    def __init__(self, 
                 dataset_name: str,
                 obj_function: str = 'mean_squared_error',
                 opt_direction: str = 'minimize'):
        """  
            Args:
                - model_name (str): name of the baseline model to be optimised
                - dataset_name (str): name of the dataset being used
                - obj_function (str): objective function name compatible with those available in sklearn.metrics. For now, only ['mean_squared_error', 'mean_absolute_error'] are accepted
                - opt_direction (str): the direction for optimisation. Depending on the metric, we should be careful in defining it (minimize vs maximize)
                - kwargs: additional kwargs for specific functions (namely for the obj_function)
        """
        self.configs = load_configs()
        data_path = self.configs.folders.data
        self.ds_name = dataset_name

        # Load our data
        train_df = pd.read_csv(os.path.join(data_path, dataset_name, f'{dataset_name}_TRAIN.tsv'), sep = '\t', header = None)
        test_df = pd.read_csv(os.path.join(data_path, dataset_name, f'{dataset_name}_TEST.tsv'), sep = '\t', header = None)
        data = np.concatenate((train_df.iloc[:, 1:].values, test_df.iloc[:, 1:].values), axis = 0)
        labels = np.concatenate((train_df.iloc[:, 0].values, test_df.iloc[:, 0].values), axis = 0)    
        # Some basic pre-processing
        le = LabelEncoder()
        labels = le.fit_transform(labels)
        # Splitting some of the data for testing
        self.optX, self.testX, _, _ = train_test_split(data, labels, test_size = 0.2, random_state = int(self.configs.general_configs.seed), stratify = labels, shuffle = True)


        # Obtain the objective function, that should be compatible to sklearn
        if obj_function is not None:
            self.obj_function_name = obj_function.strip().lower().replace(" ", "_") # NOTE: Check the compatible name in https://scikit-learn.org/stable/modules/model_evaluation.html
        else:
            self.obj_function_name = 'mean_squared_error'
        self.obj_function = getattr(metrics, self.obj_function_name)
        self.opt_direction = opt_direction

    def generate_hyperparams(self, trial):
        # NOTE: generating the hyperparameters for our Autoencoder model!
        
        # Number of encoder hidden layers
        # n_hidden_layers = trial.suggest_int("n_hidden_layers", 1, 3)
        # Encoder hidden layer sizes
        # We keep the structure compressive by encouraging decreasing sizes
        hidden_layer_choices = [8, 16, 32, 64, 128, 256]
        valid_combinations_hidden = [
            (h0, h1, h2)
            for h0 in hidden_layer_choices
            for h1 in hidden_layer_choices
            for h2 in hidden_layer_choices
            if h1 < h0 and h2 < h1
        ]
        valid_combinations_hidden_str = [
            str(combo) for combo in valid_combinations_hidden
        ]
        selected_combo_hidden_str = trial.suggest_categorical(
            "hidden_layers",
            valid_combinations_hidden_str
        )
        hidden_layers = list(ast.literal_eval(selected_combo_hidden_str))
        # Latent dimension should be smaller than the last encoder layer
        latent_dim = trial.suggest_int("latent_dim", 2, 5)
        # Activation function
        activation = trial.suggest_categorical("activation", ["relu", "leaky_relu", "elu", "tanh", "silu"])
        # Dropout
        dropout_rate = trial.suggest_float("dropout_rate", 0.0, 0.3, step = 0.05)
        # Regularisation
        l1_reg = trial.suggest_categorical("l1_reg", [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
        l2_reg = trial.suggest_categorical("l2_reg", [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
        # Learning rate
        lr = trial.suggest_categorical("lr", [1e-5, 1e-4, 1e-3, 1e-2])

        return {
            "hidden_layers": hidden_layers,
            "latent_dim": int(latent_dim),
            "activation": str(activation),
            "dropout_rate": float(dropout_rate),
            "l1_reg": float(l1_reg),
            "l2_reg": float(l2_reg),
            "lr": float(lr),
            "seed": int(self.configs.general_configs.seed)
        }


    ##########################################################################
    #################### REMAINING OPTIMISATION FUNCTIONS ####################
    ##########################################################################

    def objective(self, trial):
        """
            Objective function to evaluate our optimisation attempt
        """
        hyperparams = self.generate_hyperparams(trial)
        
        # Fitting the model with the current hyperparams
        try:
            model, _, _ = build_sparse_ae(input_shape = (self.optX.shape[1], ), **hyperparams)
            batch_size = trial.suggest_categorical("batch_size", [16, 32, 64, 128])
            model.fit(self.optX, 
                      self.optX, 
                      batch_size = batch_size, 
                      epochs = int(self.configs.ae_opt_configs.epochs) if hasattr(self.configs.ae_opt_configs, 'epochs') else 50,
                      verbose = 1, 
                      validation_split = 0.1, 
                      callbacks = [callbacks.EarlyStopping(monitor = 'val_loss', 
                                                           patience = int(self.configs.ae_opt_configs.patience) if hasattr(self.configs.ae_opt_configs, 'patience') else 1, 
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
            raise
        except Exception as e:
            trial.set_user_attr("error", str(e))
            del model
            return -1e-8 if self.opt_direction == "maximize" else 1e8

        return np.mean(score)
        
    def run_optimisation(self, **kwargs):
        """  
            Running the optimisation through optuna
        """
        
        self.study = optuna.create_study(direction = self.opt_direction, 
                                         sampler = optuna.samplers.TPESampler(seed = self.configs.general_configs.seed, warn_independent_sampling = False),
                                         pruner = optuna.pruners.MedianPruner(n_startup_trials = 20, n_warmup_steps = 1, interval_steps = 5),
                                         load_if_exists = False)
        self.study.optimize(self.objective, 
                            n_trials = kwargs.get('n_trials', 200),
                            n_jobs = 1, 
                            callbacks = [EarlyStoppingCallback(patience = 20)])


    def store_opt_results(self, opt_name: str = None, store_params: bool = True):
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
        target_folder_name = os.path.join(self.configs.folders.optimisations, 'autoencoders', opt_name if opt_name is not None else datetime.now().strftime("%Y-%m-%d %H-%M-%S"))
        os.makedirs(target_folder_name, exist_ok = True)
        df.to_csv(os.path.join(target_folder_name, 'opt_results.csv'))

        # Building a plot also with optimisation history
        fig = optuna.visualization.plot_optimization_history(self.study)
        fig.write_image(os.path.join(target_folder_name, 'opt_history.pdf'))

        # Storing the yaml with main information
        if store_params:
            store_hyperparams = Munch()
            store_hyperparams.dataset_name = self.ds_name
            store_hyperparams.final_res = np.round(df.loc[0, 'test_score'], 3)
            store_hyperparams.opt_metric = str(self.obj_function_name)
            # Storing the best hyperparams (with some cleaning to avoid auxiliary optimisation params)
            params_keys = self.study.best_trial.params.keys()
            study_best_params = self.study.best_trial.params 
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


if __name__ == '__main__':

    configs = load_configs()

    with open('datasets.yaml', 'r') as f:
        ds_list = yaml.safe_load(f)

    for ds_name in ds_list['datasets_to_use']:
        optimiser = OptimiseModel(dataset_name = ds_name)
        optimiser.run_optimisation(n_trials = configs.ae_opt_configs.n_trials if hasattr(configs.ae_opt_configs, 'n_trials') else 200)
        optimiser.store_opt_results(opt_name = ds_name, store_params = True)