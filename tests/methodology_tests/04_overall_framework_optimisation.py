"""
    Optimisation scripts for the explanation module, focused on grouping our samples into groups of similar samples. 
    In this case, we have quite a complex framework. Additionally, it should be run already accounting for the fact that we have already optimised the autoencoder, thereby defining the latent space sizes, and we have already defined the synthetic dataset sample size based on that...
"""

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
from ts_approx import ess_sampler
from ts_approx.utils import load_configs, make_serializable, identify_boundary_samples
from ts_approx.nn import build_sparse_ae
from keras import callbacks
import keras
import ast
from ts_approx.ess_sampler import ESSSampler
from sktime.classification.kernel_based import RocketClassifier
from ts_approx.explanation_module import *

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
                 alpha: float = 0.7,
                 **kwargs):
        """  
            Args:
                - model_name (str): name of the baseline model to be optimised
                - dataset_name (str): name of the dataset being used
                - alpha (float): weighting factor for the combination of the two metrics in the objective function (between 0 and 1)
                - kwargs: additional kwargs for specific functions (namely for the obj_function)
        """
        self.configs = load_configs()
        data_path = self.configs.folders.data
        self.ds_name = dataset_name
        self.alpha = alpha

        # Load our data
        train_df = pd.read_csv(os.path.join(data_path, dataset_name, f'{dataset_name}_TRAIN.tsv'), sep = '\t', header = None)
        test_df = pd.read_csv(os.path.join(data_path, dataset_name, f'{dataset_name}_TEST.tsv'), sep = '\t', header = None)
        data = np.concatenate((train_df.iloc[:, 1:].values, test_df.iloc[:, 1:].values), axis = 0)
        labels = np.concatenate((train_df.iloc[:, 0].values, test_df.iloc[:, 0].values), axis = 0)    
        # Some basic pre-processing
        le = LabelEncoder()
        labels = le.fit_transform(labels)
        self.data, self.labels = data, labels

        # Create our synthetic dataset using previously optimised information
        self._ess_sampler(**kwargs)

    def _ess_sampler(self, **kwargs):
        """
            Auxiliary function to create the synthetic dataset through the ESS sampling method, based on the optimised autoencoder and ds sizes
        """
        # Load optimised hyperparameters for autoencoder
        path = os.path.join(self.configs.folders.optimisations, 'autoencoders', self.ds_name, 'hyperparams.yaml')
        # If otpimised parameters exist
        try:
            with open(path, 'r') as f:
                hyperparams = Munch.fromDict(yaml.safe_load(f)).hyperparams
                batch_size = hyperparams.batch_size
                hyperparams.pop('batch_size',  None)
        # Otherwise, reset to default
        except:
            hyperparams = self.configs.encode_configs.dr_hyperparams
            batch_size = self.configs.encode_configs.fit_configs.batch_size
        fit_kwargs = Munch(epochs = kwargs.get('epochs', self.configs.encode_configs.fit_configs.epochs),
                          batch_size = batch_size,
                          validation_split = kwargs.get('validation_split', 0.1))

        # 1. Black-box model
        self.bb_model = RocketClassifier(rocket_transform = 'minirocket', random_state = int(self.configs.general_configs.seed))
        self.bb_model.fit(self.data, self.labels)

        # 2. Instantiate the ESS Sampler
        sampler = ESSSampler(X = self.data, y = self.labels,
                             bb_model = self.bb_model,
                             dr_model_name = 'sparse_ae',
                             seed = int(self.configs.general_configs.seed))
        self.ae, _, _, _ = sampler.fit_dr_approach(dr_kwargs = hyperparams,
                                                fit_kwargs = fit_kwargs)
        
        # 3. Creating a latent space representation of our data through the optimised autoencoder
        lat_space = hyperparams.latent_dim
        # If latent space is 2 or 3, we don't need a very large synth dataset to get full coverage
        if lat_space in [2, 3]:
            n_synth_samples = self.configs.latent_space_synth_ds_sizes[lat_space]
        else:
            n_synth_samples = self.configs.latent_space_synth_ds_sizes['default']
        n_synth_samples = 5000
        n_back_samples = 20   # NOTE: Fix at 20 for now

        self.synth_encodedX, self.synthY, _ = sampler.generate_synth_dataset(
                                                    n_samples = n_synth_samples,
                                                    n_original_samples = n_back_samples,
                                                    seed = int(self.configs.general_configs.seed)
        )
        self.synthX = sampler.decode_data(self.synth_encodedX)


    def generate_hyperparams(self, trial):
        # NOTE: generating the hyperparameters for our overall framework. Those can be accessed in the configs file
        # 1. KNN parameters
        # 2. Domain discretization parameters
        # 3. top path selection parameters
        # 4. Sample grouping parameters
        
        # 1. KNN parameters
        n_neighbors = trial.suggest_int('n_neighbors', 3, 11, step = 2)
        weights = trial.suggest_categorical('weights', ['uniform', 'distance'])
        knn_metric = trial.suggest_categorical('knn_metric', ['euclidean', 'manhattan', 'minkowski'])
        knn_params = dict(n_neighbors = n_neighbors, weights = weights, metric = knn_metric)

        # 2. Domain discretization parameters
        y_grid = trial.suggest_int('y_grid', 5, 20, step = 1)
        chain_code_deg = trial.suggest_int('chain_code_deg', 15, 45, 5)
        discrete_params = dict(y_grid = y_grid, chain_code_deg = chain_code_deg)

        # 3. Top path selection hyperparams
        # NOTE: I'll keep for now the number of viterbi paths and prob_threshold as fixed params... Not that relevant
        w_dist_top_path = trial.suggest_float('w_dist_top_path', 0.1, 0.9, step = 0.1)
        top_path_params = dict(w_dist = w_dist_top_path)

        # 4. Sample grouping
        group_metric = trial.suggest_categorical('group_metric', ['euclidean', 'manhattan', 'hamming'])
        w_dist_group = trial.suggest_float('w_dist_group', 0.1, 0.9, step = 0.1)
        min_samples_per_group = trial.suggest_float('min_samples_per_group', 0.05, 0.2, step = 0.05)
        sample_grouping_params = dict(metric = group_metric, w_dist = w_dist_group, min_samples_per_group = min_samples_per_group)

        return knn_params, discrete_params, top_path_params, sample_grouping_params

    def objective(self, trial):
        """
            Objective function to evaluate our optimisation attempt
        """
        knn_params, discrete_params, top_path_params, sample_grouping_params = self.generate_hyperparams(trial)
        
        obj_value = []

        # Following the different steps on the 00_overall_test.py file
        try:
            
            # 1. KNN fitting to identify
            _, _, synth_ds_info = identify_boundary_samples(
                encoded_X = self.synth_encodedX,
                labels = self.synthY,
                min_proportion = float(self.configs.grouping_configs.min_proportion),
                knn_kwargs = knn_params
            )

            # Looping through the identified groups
            for class_combo, info in synth_ds_info.items():

                if len(class_combo) > 2:
                    print(f"Class combo {class_combo} has more than 2 classes, skipping for now...")
                    continue

                class_combo = tuple(int(x) for x in class_combo)
                # overall_info[class_combo] = Munch()
                combo_samples_idx = info['indexes']
                combo_samples = self.synthX[combo_samples_idx]

                # 2. Domain discretization
                y_bins = create_position_grid(bounds = (np.min(combo_samples), np.max(combo_samples)),
                                      y_grid = discrete_params['y_grid'],
                                      eps = float(self.configs.general_configs.eps))
                synthX_position_grid = assign_to_grid(samples = combo_samples, y_bins = y_bins)

                # Auxiliary steps - computing transition probabilities
                init_synth_transition_probs, synth_transition_probs = retrieve_path_probabilities(
                    n_timesteps = combo_samples.shape[1], 
                    position_grid = synthX_position_grid, 
                    y_grid = discrete_params['y_grid'])
                
                # 3. Top path selection
                top_paths, _, top_probs = top_k_viterbi_paths(
                    initial_probs = init_synth_transition_probs, 
                    transition_probs = synth_transition_probs, 
                    eps = float(self.configs.general_configs.eps), 
                    k_final = self.configs.explanation_configs.path_selection.n_viterbi_paths, 
                    prob_threshold = self.configs.explanation_configs.path_selection.prob_threshold
                    )                 
                top_diverse_paths = select_n_diverse_paths(
                    paths = top_paths, 
                    probs = top_probs,
                    w_dist = top_path_params['w_dist'], 
                    )

                # Auxiliary steps - create chain encoding of the top paths + all samples
                synthX_chain_codes = create_chain_code_encoding(
                    samples = synthX_position_grid,
                    deg = discrete_params['chain_code_deg']
                    )
                top_diverse_paths_chain_codes = create_chain_code_encoding(
                    samples = top_diverse_paths,
                    deg = discrete_params['chain_code_deg']
                    )
                
                # 4. Grouping of samples based on the paths
                groups, final_distances, distances, chain_distances = sample_grouping(
                    base_paths = top_diverse_paths,
                    base_chain_codes = top_diverse_paths_chain_codes,
                    sample_paths = synthX_position_grid,
                    sample_chain_codes = synthX_chain_codes,
                    metric = sample_grouping_params['metric'],
                    w_path_dist = sample_grouping_params['w_dist'],
                    return_distances = True
                    )
                corrected_groups = correct_groups(
                    groups = groups,
                    n_base_paths = top_diverse_paths.shape[0],
                    distances = final_distances,
                    min_samples_per_group = sample_grouping_params['min_samples_per_group']
                    )        
                # Correcting the distances and chain distances only on the final groups      
                final_groups = np.unique(corrected_groups)
                distances, chain_distances = distances[:, final_groups], chain_distances[:, final_groups]
                corrected_groups = np.searchsorted(final_groups, corrected_groups)

                #### LOSS FUNCTION COMPUTATION ###
                loss = self._compute_obj_function(corrected_groups, distances, alpha = self.alpha)
                # loss = self._compute_obj_function_2(corrected_groups, distances, chain_distances, alpha = self.alpha)
                obj_value.append(loss)

            return np.mean(obj_value)

        except Exception as e:
            trial.set_user_attr("error", str(e))
            return 1e8

    def _compute_obj_function(self, groups, distances, alpha):
        """
            Auxiliary function to help compute the objective function for the optimisation process, based on the grouping results. For now, it is given as a combination of a compactness metric (evaluates distances between samples to the same group + chain code distances) and a balance metric (evaluates the distribution of samples across groups, with the idea that we don't want very unbalanced groups). The final objective is given as a combination of those two metrics, with some weighting factor.
            Args:
                - groups: array with the group assignment for each sample
                - distances: array with the distance of each sample to each base path (or group)
                - chain_distances: array with the chain code distances of each sample to each base path (or group)
                - alpha: weighting factor for the compactness metric (between 0 and 1)
        """

        # Compactness
        per_sample_dists = distances[np.arange(len(distances)), groups]
        compactness = (np.mean(per_sample_dists) / (np.median(distances) + float(self.configs.general_configs.eps)))

        # Balance
        n_groups = len(np.unique(groups))
        group_counts = np.bincount(groups, minlength = n_groups)
        proportions = group_counts / (np.sum(group_counts) + float(self.configs.general_configs.eps))
        target_proportions = np.ones(n_groups) / n_groups
        balance = np.mean((proportions - target_proportions) ** 2)

        # Final objective
        return alpha*compactness + (1-alpha)*balance

    def _compute_obj_function_2(self, groups, distances, chain_distances, alpha = 0.6, beta = 0.3, gama = 0.1):
        """
            Auxiliary function to help compute the objective function for the optimisation process, based on the grouping results. For now, it is given as a combination of a compactness metric (evaluates distances between samples to the same group + chain code distances) and a balance metric (evaluates the distribution of samples across groups, with the idea that we don't want very unbalanced groups). The final objective is given as a combination of those two metrics, with some weighting factor.
            Args:
                - groups: array with the group assignment for each sample
                - distances: array with the distance of each sample to each base path (or group)
                - chain_distances: array with the chain code distances of each sample to each base path (or group)
                - alpha: weighting factor for the compactness metric (between 0 and 1)
                - beta: weighting factor for the chain code distances compactness metric (between 0 and 1)
                - gama: weighting factor for the weights (between 0 and 1)
        """

        # Compactness
        per_sample_dists = distances[np.arange(len(distances)), groups]
        per_sample_chain_dists = chain_distances[np.arange(len(chain_distances)), groups]
        compactness_dist = (np.mean(per_sample_dists) / (np.median(distances) + float(self.configs.general_configs.eps)))
        compactness_chain_dist = (np.mean(per_sample_chain_dists) / (np.median(chain_distances) + float(self.configs.general_configs.eps)))

        # Balance
        n_groups = len(np.unique(groups))
        group_counts = np.bincount(groups, minlength = n_groups)
        proportions = group_counts / (np.sum(group_counts) + float(self.configs.general_configs.eps))
        target_proportions = np.ones(n_groups) / n_groups
        balance = np.mean((proportions - target_proportions) ** 2)

        # Final objective
        return alpha*compactness_dist + beta*compactness_chain_dist + (gama)*balance
        
    def run_optimisation(self, **kwargs):
        """  
            Running the optimisation through optuna
        """
        
        self.study = optuna.create_study(
            direction = 'minimize', 
            sampler = optuna.samplers.TPESampler(seed = self.configs.general_configs.seed, warn_independent_sampling = False),
            load_if_exists = False
            )
        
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
        for i, trial in enumerate(self.study.trials):
            df = pd.concat([df, pd.concat([pd.DataFrame(trial.params, index = [i]), pd.DataFrame([trial.user_attrs], index = [i]), pd.DataFrame({'test_score': trial.value}, index = [i])], axis = 1)], axis = 0)
        cols_to_delete = [col for col in df.columns if 'aux' in col]
        df.drop(columns = cols_to_delete, inplace = True)
        df = df.sort_values(by = 'test_score', ascending = True)
        df.reset_index(drop = False, inplace = True)
        df.rename(columns = {'index': 'trial_no'}, inplace = True)

        # Storing the df in the specific folder
        target_folder_name = os.path.join(self.configs.folders.optimisations, 'exp_module', opt_name if opt_name is not None else datetime.now().strftime("%Y-%m-%d %H-%M-%S"))
        os.makedirs(target_folder_name, exist_ok = True)
        df.to_csv(os.path.join(target_folder_name, 'opt_results.csv'))

        # # Building a plot also with optimisation history
        # fig = optuna.visualization.plot_optimization_history(self.study)
        # fig.write_image(os.path.join(target_folder_name, 'opt_history.pdf'))

        # Storing the yaml with main information
        if store_params:
            store_hyperparams = Munch()
            store_hyperparams.dataset_name = self.ds_name
            store_hyperparams.final_res = np.round(df.loc[0, 'test_score'], 3)

            # Manually mapping the hyperparams to the different parts of the framework (aligned with the configs nomenclature!)
            store_hyperparams.hyperparams = Munch()
            store_hyperparams.hyperparams.knn_hyperparams = dict(
                n_neighbors = self.study.best_trial.params['n_neighbors'],
                weights = self.study.best_trial.params['weights'],
                metric = self.study.best_trial.params['knn_metric']
            )
            store_hyperparams.hyperparams.disretization = dict(
                y_grid = self.study.best_trial.params['y_grid'],
                chain_code_deg = self.study.best_trial.params['chain_code_deg']
            )
            store_hyperparams.hyperparams.path_selection = dict(
                w_dist = self.study.best_trial.params['w_dist_top_path']
            )
            store_hyperparams.hyperparams.grouping = dict(
                metric = self.study.best_trial.params['group_metric'],
                w_dist = self.study.best_trial.params['w_dist_group'],
                min_samples_per_group = self.study.best_trial.params['min_samples_per_group']
            )
            if 'error' in store_hyperparams.hyperparams:
                del store_hyperparams.hyperparams['error']     

            store_hyperparams_dict = store_hyperparams.toDict()
            store_hyperparams_dict = make_serializable(store_hyperparams_dict)
            with open(os.path.join(target_folder_name, "hyperparams.yaml"), "w") as f:
                yaml.safe_dump(store_hyperparams_dict, f, sort_keys = False)


if __name__ == '__main__':

    configs = load_configs()

    ds_name = 'ItalyPowerDemand'

    optimiser = OptimiseModel(dataset_name = ds_name)
    optimiser.run_optimisation(n_trials = configs.explainability_opt_configs.n_trials if hasattr(configs.explainability_opt_configs, 'n_trials') else 200)
    optimiser.store_opt_results(opt_name = ds_name, store_params = True)