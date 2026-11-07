"""
    Class for the proposed framework optimisation, up to prototype generation.
"""

import numpy as np
import os
import pandas as pd
from sklearn.model_selection import train_test_split
import yaml
from munch import Munch
import optuna
from decode_ts.utils import load_configs, make_serializable, load_processed_data, get_logger, encode_data, decode_data, base_bb_models, batch_predict
from decode_ts.explanation_module import identify_boundary_samples, fit, predict
from sklearn.metrics import silhouette_score
import argparse
import warnings
import joblib
from copy import deepcopy
warnings.filterwarnings("ignore", module="sklearn")
import logging
from keras.models import load_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", help = "Whether to use a specific dataset or all", default = 'all')
    parser.add_argument("-m", "--model", help = "Whether to use a specific model or all", default = 'all')
    return parser.parse_args()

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


class DecodeTSOpt:

    def __init__(self, 
                 dataset_name: str,
                 seed: int,
                 logger = None,
                 model_name: str = None):
        """  
            Args:
                - model_name (str): name of the baseline model to be optimised
                - dataset_name (str): name of the dataset being used
                - seed (int): random seed for reproducibility
        """
        self.configs = load_configs()
        self.ds_name = dataset_name
        self.seed = seed
        self.model_name = model_name
        self.logger = logger if logger is not None else logging.getLogger(__name__)

        # Load our original data
        _, _, self.realX, self.realY, _, _ = load_processed_data(ds_name = self.ds_name, seed = self.seed, processed_data_path = self.configs.folders.data)    
        # Load the remaining important info
        self._load_relevant_info()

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

    def _load_relevant_info(self):
        """
            Auxiliary init function to load some relevant information that will be used. That includes:
            - bb_model: the fitted black-box model for the dataset. Note that I will be using the model with the best performance on the real data - see results/baseline_metrics/seed_{self.seed}/metrics.csv
            - synth_data: the synthetic optimisation dataset ess_opt.npz
        """

        # 1. Load the results, filter the dataset, and find the top performing baseline model + load it. This only occurs IF NO BASE MODEL IS PROVIDED FOR TRAINING
        if self.model_name is None:
            overall_metrics = pd.read_csv(os.path.join(self.configs.folders.results, 'baseline_metrics', f'seed_{self.seed}', 'metrics.csv'))
            ds_metrics = overall_metrics[overall_metrics['dataset'] == self.ds_name.lower()]
            self.model_name = ds_metrics.sort_values(by = 'mcc', ascending = False).reset_index(drop = True).loc[0, 'model']

        # 2. Load the previously trained black-box model. If there is none, we'll fit it now
        model_path = os.path.join(self.configs.folders.models, self.ds_name.lower(), f"seed_{self.seed}", f"{self.model_name}.joblib")
        if os.path.exists(model_path):
            self.bb_model = joblib.load(model_path)
        else:
            base_models = base_bb_models(seed = self.seed)
            self.bb_model = deepcopy(base_models[self.model_name])
            self.bb_model.fit(self.realX, self.realY)
            # Store the fitted model
            joblib.dump(self.bb_model, model_path)


        # 3. Load the encoded dataset that was previously created and decode it
        encoded_data = np.load(os.path.join(self.configs.folders.data, self.ds_name.lower(), f"seed_{self.seed}", f'ess_opt_encoded_dataset.npy'))
        ae = load_model(os.path.join(self.configs.folders.models, self.ds_name.lower(), f"seed_{self.seed}", 'autoencoder.keras'))
        decoder = ae.get_layer('decoder')
        synth_data = decode_data(decoder, encoded_data)
        self.synthX = synth_data['synthX']
        self.synth_encodedX = synth_data['synth_encodedX']
        # Label the synthetic dataset with the black-box model
        self.synthY = batch_predict(model = self.bb_model, X = self.synthX, batch_size = 2000)

        del ae, decoder, synth_data, encoded_data


    def _choose_stratified_split(self, X, y, max_samples = 5000):
        """
            Function applied to the silhouette score computation, creating a balanced stratified split of the dataset, if the dataset is too large. This is useful to avoid memory issues and to speed up the optimisation process.
            Args:
                - X: input data
                - y: labels
                - random_state: random state for reproducibility
                - max_samples: maximum number of samples to keep in the split
        """
        idxs = np.arange(len(X))

        if len(X) > max_samples:
            _, counts = np.unique(y, return_counts=True)

            if np.any(counts < 2):
                return X, y

            idxs, _ = train_test_split(
                idxs,
                train_size = max_samples,
                stratify = y,
                random_state = self.seed
            )

        return X[idxs], y[idxs]

    def generate_hyperparams(self, trial):
        # NOTE: generating the hyperparameters for our overall framework. Those can be accessed in the configs file
        # 1. Domain discretization parameters
        # 2. top path selection parameters
        # 3. Sample grouping parameters

        # 1. Domain discretization parameters
        y_grid = trial.suggest_int('y_grid', 15, 35, step = 1)
        chain_code_deg = trial.suggest_categorical('chain_code_deg', [5, 6, 9, 10, 12, 15, 18, 20, 30, 36, 45])   # All are divisors of 180/360
        discrete_params = dict(y_grid = y_grid, chain_code_deg = chain_code_deg)

        # 2. KNN hyperparams 
        n_neighbors = trial.suggest_categorical('n_neighbors', [5, 9, 15, 21, 31])
        knn_metric = trial.suggest_categorical('knn_metric', ['euclidean', 'manhattan'])
        knn_params = dict(n_neighbors = n_neighbors, metric = knn_metric)

        # 3. Top path selection hyperparams
        # NOTE: I'll keep for now the number of viterbi paths and prob_threshold as fixed params... Not that relevant
        # n_viterbi_paths = trial.suggest_categorical('n_viterbi_paths', [5, 10, 20, 50])
        n_viterbi_paths = 10
        w_dist_top_path = trial.suggest_float('w_dist_top_path', 0.2, 0.8, step = 0.1)
        penalty = trial.suggest_categorical('penalty', [0.1, 0.25, 0.5, 1.0, 2.0])
        top_path_metric = trial.suggest_categorical('top_path_metric', ['euclidean', 'manhattan', 'hamming'])
        # N = 5
        # fit = trial.suggest_categorical('fit', ['pointfit', 'bestfit'])
        # it = trial.suggest_categoricaleuclide('it', ['adjusted', 'original', 'none'])
        # limit = trial.suggest_int('limit', 5, 20, step = 5)
        top_path_params = dict(w_dist = w_dist_top_path, n_viterbi_paths = n_viterbi_paths, penalty = penalty, metric = top_path_metric) # N = N) 

        # 4. Sample grouping
        group_metric = trial.suggest_categorical('group_metric', ['euclidean', 'manhattan', 'hamming'])
        w_dist_group = trial.suggest_float('w_dist_group', 0.2, 0.8, step = 0.1)
        min_samples_per_group = 0.02
        sample_grouping_params = dict(metric = group_metric, w_dist = w_dist_group, min_samples_per_group = min_samples_per_group)

        return discrete_params, top_path_params, knn_params, sample_grouping_params


    def objective(self, trial):
        """
            Objective function to evaluate our optimisation attempt
        """
        discrete_params, top_path_params, grouping_params, sample_grouping_params = self.generate_hyperparams(trial)
        # Generate hyperparams as they are in the remaining files
        hyperparams = Munch()
        hyperparams.knn_hyperparams = Munch(grouping_params)
        hyperparams.discretization = Munch(discrete_params)
        hyperparams.path_selection = Munch(top_path_params)
        hyperparams.grouping = Munch(sample_grouping_params)

        # 1. Apply the KNN method to identify the boundary samples and the different class samples
        _, _, synth_ds_info, _ = identify_boundary_samples(
            encoded_X = self.synth_encodedX,
            labels = self.synthY,
            min_proportion = float(self.configs.grouping_configs.min_proportion),
            knn_kwargs = hyperparams.knn_hyperparams,
        )

        obj_value = []
        class_counts = []

        # Following the different steps on the 00_overall_test.py file
        try:

            # Extracting the explanation information for the synthetic dataset
            explanation_info = fit(
                    configs = self.configs,
                    ds_name = self.ds_name,
                    synthX = self.synthX,
                    knn_ds_info = synth_ds_info,
                    explanation_hyperparams = hyperparams,
                    seed = self.seed
            )
            # Predicting the group labels for the synthetic dataset
            pred_info = predict(
                    explanation_info = explanation_info,
                    configs = self.configs,
                    ds_name = self.ds_name,
                    X = self.synthX,
                    explanation_hyperparams = hyperparams,
                    knn_ds_info = synth_ds_info,
            )

            # COMPUTING THE LOSS FUNCTION FOR THE EXPLANATION MODULE
            obj_value = []
            class_counts = []

            for _, info_dict in pred_info.items():
                # Retrieve relevant information
                sample_idxs = info_dict.sample_idxs
                combo_samples = self.synthX[sample_idxs]
                group_labels = info_dict.group_labels
                n_groups = len(np.unique(group_labels))
                # Compute the loss term for the group
                if n_groups <= 1:
                    loss = -0.5   # NOTE: we penalize, but not that much, the solutions with only 1 group, since it is a valid solution and silhouette score cannot be computed
                elif np.any(np.unique(group_labels, return_counts = True)[1] == 1):
                    loss = -1.0   # NOTE: if we have groups with only 1 sample, we penalize a lot the solution, since it is not really a grouping + silhouette score cannot be computed
                else:
                    # Choose a stratified split of the samples for silhouette score computation
                    # Auxiliary step - compute the 
                    evaluation_samples, evaluation_groups = self._choose_stratified_split(
                            X = combo_samples, 
                            y = group_labels, 
                            max_samples = 2500)  # NOTE: max_samples is set to 2500 to avoid memory issues and speed up silhouette score computation
                    loss = silhouette_score(X = evaluation_samples, 
                                            labels = evaluation_groups, 
                                            metric = "euclidean",
                                            random_state = self.seed
                                            )

                obj_value.append(loss)
                class_counts.append(len(combo_samples))

            # return np.mean(np.sum(np.array(obj_value) * np.array(class_counts)/(np.sum(np.array(class_counts)))))  # Weighted average of the silhouette scores (give more weight to the larger groups)
            final_score = np.mean(np.array(obj_value))
            if self.logger is not None:
                self.logger.debug(f"Trial no. {trial.number} | Score: {final_score}")
            return final_score

        except Exception as e:
            trial.set_user_attr("error", str(e))
            if self.logger is not None:
                self.logger.debug(f"Trial no. {trial.number} | Error: {e} | Score: -1e8")
            return -1e8


        
    def run_optimisation(self, **kwargs):
        """  
            Running the optimisation through optuna
        """
        
        self.study = optuna.create_study(
            direction = 'maximize', 
            sampler = optuna.samplers.TPESampler(seed = self.seed, warn_independent_sampling = False),
            load_if_exists = False
            )
        
        self.study.optimize(self.objective, 
                            n_trials = kwargs.get('n_trials', 200),
                            n_jobs = 1, 
                            callbacks = [EarlyStoppingCallback(patience = kwargs.get('patience', 20)), self.log_trial])


    def store_opt_results(self, store_params: bool = True):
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
        df = df.sort_values(by = 'test_score', ascending = False)
        df.reset_index(drop = False, inplace = True)
        df.rename(columns = {'index': 'trial_no'}, inplace = True)

        # Storing the df in the specific folder
        target_folder_name = os.path.join(self.configs.folders.optimisations, 'exp_module', self.ds_name, f"seed_{self.seed}")
        os.makedirs(target_folder_name, exist_ok = True)
        df.to_csv(os.path.join(target_folder_name, 'opt_results.csv'))

        # Storing the yaml with main information
        if store_params:
            store_hyperparams = Munch()
            store_hyperparams.dataset_name = self.ds_name
            store_hyperparams.final_res = np.round(df.loc[0, 'test_score'], 3)

            # Manually mapping the hyperparams to the different parts of the framework (aligned with the configs nomenclature!)
            store_hyperparams.hyperparams = Munch()
            store_hyperparams.hyperparams.discretization = dict(
                y_grid = self.study.best_trial.params['y_grid'],
                chain_code_deg = self.study.best_trial.params['chain_code_deg']
            )
            store_hyperparams.hyperparams.knn_hyperparams = dict(
                n_neighbors = self.study.best_trial.params['n_neighbors'],
                metric = self.study.best_trial.params['knn_metric']
            )
            store_hyperparams.hyperparams.path_selection = dict(
                w_dist = self.study.best_trial.params['w_dist_top_path'],
                n_viterbi_paths = 10,
                penalty = self.study.best_trial.params['penalty'],
                metric = self.study.best_trial.params['top_path_metric'],
                # N = 5
                # fit = self.study.best_trial.params['fit'],
                # it = self.study.best_trial.params['it'],
                # limit = self.study.best_trial.params['limit']
            )
            store_hyperparams.hyperparams.grouping = dict(
                metric = self.study.best_trial.params['group_metric'],
                w_dist = self.study.best_trial.params['w_dist_group'],
                min_samples_per_group = 0.02,
            )
            if 'error' in store_hyperparams.hyperparams:
                del store_hyperparams.hyperparams['error']     

            store_hyperparams_dict = store_hyperparams.toDict()
            store_hyperparams_dict = make_serializable(store_hyperparams_dict)
            with open(os.path.join(target_folder_name, "hyperparams.yaml"), "w") as f:
                yaml.safe_dump(store_hyperparams_dict, f, sort_keys = False)

        if self.logger is not None:
            self.logger.info(f"Optimisation finished for dataset {self.ds_name} | Best score: {np.round(df.loc[0, 'test_score'], 3)} | Best hyperparams stored at: {os.path.join(target_folder_name, 'hyperparams.yaml')}")