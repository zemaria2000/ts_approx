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
import optuna
optuna.logging.set_verbosity(optuna.logging.INFO)
from ts_approx.utils import load_configs, make_serializable, load_processed_data
from ts_approx.nn import build_sparse_ae
from ts_approx.ess_sampler import ESSSampler
from sktime.classification.kernel_based import RocketClassifier
from ts_approx.explanation_module import *
from sklearn.metrics import silhouette_score
import argparse
import warnings
warnings.filterwarnings("ignore", module="sklearn")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", help = "Whether to use a specific dataset or all", default = 'all')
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
        self.ds_name = dataset_name
        self.alpha = alpha

        # Load our data
        # NOTE: USAR TODOS OS DADOS
        # _, _, self.optX, self.optY, _, _ = load_processed_data(ds_name = self.ds_name, processed_data_path = self.configs.folders.processed_data)
        _, _, self.optX, self.optY, _, _ = load_processed_data(ds_name = self.ds_name, processed_data_path = self.configs.folders.processed_data)    

        # Create our synthetic dataset using previously optimised information
        self._ess_sampler(**kwargs)

    def _choose_stratified_split(self, X, y, random_state = 42, max_samples = 5000):
        """
            Function to create a balanced stratified split of the dataset, if the dataset is too large. This is useful to avoid memory issues and to speed up the optimisation process. It is applied for silhouette score caluclation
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
                train_size=max_samples,
                stratify=y,
                random_state=random_state
            )

        return X[idxs], y[idxs]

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
                          validation_split = kwargs.get('validation_split', self.configs.encode_configs.fit_configs.validation_split))

        # Load also the knn hyperparams for the ESS sampler (grouping configs)
        grouping_hyperparams = self.configs.grouping_configs

        # 1. Black-box model
        self.bb_model = RocketClassifier(rocket_transform = 'minirocket', random_state = int(self.configs.general_configs.seed))
        self.bb_model.fit(self.optX, self.optY)

        # 2. Instantiate the ESS Sampler
        sampler = ESSSampler(X = self.optX, y = self.optY,
                             dr_model_name = 'sparse_ae',
                             seed = int(self.configs.general_configs.seed))
        self.ae, _, _, _ = sampler.fit_dr_approach(dr_kwargs = hyperparams,
                                                fit_kwargs = fit_kwargs)
        
        # 3. Creating a latent space representation of our data through the optimised autoencoder
        n_synth_samples = int(self.configs.latent_space_synth_ds_sizes[hyperparams['latent_dim']])
        n_back_samples = int(min(self.configs.latent_space_synth_ds_sizes.n_background_samples, self.optX.shape[0]))

        self.synth_encodedX, _ = sampler.generate_synth_samples(
                                                    n_samples = n_synth_samples,
                                                    n_original_samples = n_back_samples,
                                                    seed = int(self.configs.general_configs.seed)
        )
        self.synthX = sampler.decode_data(self.synth_encodedX)
        self.synthY = self.bb_model.predict(self.synthX)

        # 4. Apply the KNN method to identify the boundary samples and the different class samples
        _, _, self.synth_ds_info, _ = identify_boundary_samples(
            encoded_X = self.synth_encodedX,
            labels = self.synthY,
            min_proportion = float(grouping_hyperparams.min_proportion),
            knn_kwargs = grouping_hyperparams.knn_hyperparams
        )

    def generate_hyperparams(self, trial):
        # NOTE: generating the hyperparameters for our overall framework. Those can be accessed in the configs file
        # 1. Domain discretization parameters
        # 2. top path selection parameters
        # 3. Sample grouping parameters

        # 1. Domain discretization parameters
        y_grid = trial.suggest_categorical('y_grid', [15, 20, 25, 30, 35])
        chain_code_deg = trial.suggest_categorical('chain_code_deg', [5, 6, 9, 10, 12, 15, 18, 20, 30, 36, 45])   # All are divisors of 180/360
        discrete_params = dict(y_grid = y_grid, chain_code_deg = chain_code_deg)

        # 3. Top path selection hyperparams
        # NOTE: I'll keep for now the number of viterbi paths and prob_threshold as fixed params... Not that relevant
        # n_viterbi_paths = trial.suggest_categorical('n_viterbi_paths', [5, 10, 20, 50])
        n_viterbi_paths = trial.suggest_categorical('n_viterbi_paths', [10])
        w_dist_top_path = trial.suggest_float('w_dist_top_path', 0.2, 0.8, step = 0.1)
        penalty = trial.suggest_categorical('penalty', [0.1, 0.25, 0.5, 1.0])
        top_path_metric = trial.suggest_categorical('top_path_metric', ['euclidean', 'manhattan', 'hamming'])
        N = 5
        # fit = trial.suggest_categorical('fit', ['pointfit', 'bestfit'])
        # it = trial.suggest_categoricaleuclide('it', ['adjusted', 'original', 'none'])
        # limit = trial.suggest_int('limit', 5, 20, step = 5)
        top_path_params = dict(w_dist = w_dist_top_path, n_viterbi_paths = n_viterbi_paths, penalty = penalty, metric = top_path_metric, N = N) 

        # 4. Sample grouping
        group_metric = trial.suggest_categorical('group_metric', ['euclidean', 'manhattan', 'hamming'])
        w_dist_group = trial.suggest_float('w_dist_group', 0.2, 0.8, step = 0.1)
        min_samples_per_group = trial.suggest_categorical('min_samples_per_group', [0.10])
        sample_grouping_params = dict(metric = group_metric, w_dist = w_dist_group, min_samples_per_group = min_samples_per_group)

        return discrete_params, top_path_params, sample_grouping_params

    def objective(self, trial):
        """
            Objective function to evaluate our optimisation attempt
        """
        discrete_params, top_path_params, sample_grouping_params = self.generate_hyperparams(trial)
        
        obj_value = []
        class_counts = []

        # Following the different steps on the 00_overall_test.py file
        try:
        
            # 1. Domain discretization
            y_bins = create_position_grid(bounds = (np.min(self.synthX), np.max(self.synthX)),
                                    y_grid = discrete_params['y_grid'],
                                    eps = float(self.configs.general_configs.eps))
            synthX_position_grid = assign_to_grid(samples = self.synthX, y_bins = y_bins)
            synthX_chain_codes = create_chain_code_encoding(
                    samples = synthX_position_grid,
                    deg = discrete_params['chain_code_deg']
                    )

            # Looping through the identified groups
            for class_combo, info in self.synth_ds_info.items():

                if len(class_combo) > 2:
                    print(f"Class combo {class_combo} has more than 2 classes, skipping for now...")
                    continue

                class_combo = tuple(int(x) for x in class_combo)
                # overall_info[class_combo] = Munch()
                combo_samples_idx = info['indexes']
                combo_samples = self.synthX[combo_samples_idx]
                combo_samples_discrete_grid = synthX_position_grid[combo_samples_idx]
                combo_samples_chain_codes = synthX_chain_codes[combo_samples_idx]

                # We have 1 or 2 samples only. Grouping is inefficient, solution is highly undesirable
                if len(combo_samples) <= 2:
                    loss = -1.0
                    obj_value.append(loss)
                    class_counts.append(len(combo_samples))
                    continue

                # 2. Auxiliary steps - computing transition probabilities
                init_synth_transition_probs, synth_transition_probs = retrieve_path_probabilities(
                    n_timesteps = combo_samples.shape[1], 
                    position_grid = combo_samples_discrete_grid, 
                    y_grid = discrete_params['y_grid'])
                
                # 3. Top path selection
                top_paths, top_log_probs = diverse_viterbi_paths(
                    initial_probs = init_synth_transition_probs, 
                    transition_probs = synth_transition_probs, 
                    n_paths = top_path_params['n_viterbi_paths'],
                    eps = float(self.configs.general_configs.eps), 
                    penalty = top_path_params['penalty'], 
                    show_progress = False
                    )                 
                top_diverse_paths, _, _ = select_n_diverse_paths_greedy(
                    paths = top_paths, 
                    log_probs = top_log_probs,
                    w_dist = top_path_params['w_dist'], 
                    metric = top_path_params['metric'],
                    N = top_path_params['N']
                    # fit = top_path_params['fit'],
                    # it = top_path_params['it'],
                    # limit = top_path_params['limit']
                    )

                # Auxiliary steps - create chain encoding of all samples
                
                top_diverse_paths_chain_codes = create_chain_code_encoding(
                    samples = top_diverse_paths,
                    deg = discrete_params['chain_code_deg']
                    )
                
                # 4. Grouping of samples based on the paths
                groups, final_distances, distances, chain_distances = sample_grouping(
                    base_paths = top_diverse_paths,
                    base_chain_codes = top_diverse_paths_chain_codes,
                    sample_paths = combo_samples_discrete_grid,
                    sample_chain_codes = combo_samples_chain_codes,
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
                # Only have 1 group - prototype generation is not really a grouping, and silhouette score should be penalised
                if len(final_groups) <= 1:
                    loss = -0.5    # NOTE: we penalize, but not that much, the solutions with only 1 group, since it is a valid solution and silhouette score cannot be computed
                # Only have groups with 1 sample - highly undesirable solution (although it will not happen due to limitations on the min_samples_per_group parameter, but just in case)
                elif np.any(np.unique(corrected_groups, return_counts = True)[1] == 1):
                    loss = -1.0   # NOTE: if we have groups with only 1 sample, we penalize a lot the solution, since it is not really a grouping + silhouette score cannot be computed
                else:
                    evaluation_samples, evaluation_groups = self._choose_stratified_split(X = combo_samples_discrete_grid, y = corrected_groups, random_state = int(self.configs.general_configs.seed), max_samples = 2500)  # NOTE: max_samples is set to 2500 to avoid memory issues and speed up silhouette score computation
                    loss = silhouette_score(X = evaluation_samples, 
                                            labels = evaluation_groups, 
                                            metric = sample_grouping_params['metric'],
                                            random_state = int(self.configs.general_configs.seed))
                obj_value.append(loss)
                class_counts.append(len(combo_samples))

            return np.mean(np.sum(np.array(obj_value) * np.array(class_counts)/(np.sum(np.array(class_counts)))))  # Weighted average of the silhouette scores (give more weight to the larger groups)

        except Exception as e:
            trial.set_user_attr("error", str(e))
            return -1e8


        
    def run_optimisation(self, **kwargs):
        """  
            Running the optimisation through optuna
        """
        
        self.study = optuna.create_study(
            direction = 'maximize', 
            sampler = optuna.samplers.TPESampler(seed = self.configs.general_configs.seed, warn_independent_sampling = False),
            load_if_exists = False
            )
        
        self.study.optimize(self.objective, 
                            n_trials = kwargs.get('n_trials', 200),
                            n_jobs = 1, 
                            callbacks = [EarlyStoppingCallback(patience = 50)])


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
        df = df.sort_values(by = 'test_score', ascending = False)
        df.reset_index(drop = False, inplace = True)
        df.rename(columns = {'index': 'trial_no'}, inplace = True)

        # Storing the df in the specific folder
        target_folder_name = os.path.join(self.configs.folders.optimisations, 'exp_module', opt_name.lower() if opt_name is not None else datetime.now().strftime("%Y-%m-%d %H-%M-%S"))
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

            # Manually mapping the hyperparams to the different parts of the framework (aligned with the configs nomenclature!)
            store_hyperparams.hyperparams = Munch()
            store_hyperparams.hyperparams.discretization = dict(
                y_grid = self.study.best_trial.params['y_grid'],
                chain_code_deg = self.study.best_trial.params['chain_code_deg']
            )
            store_hyperparams.hyperparams.path_selection = dict(
                w_dist = self.study.best_trial.params['w_dist_top_path'],
                n_viterbi_paths = self.study.best_trial.params['n_viterbi_paths'],
                penalty = self.study.best_trial.params['penalty'],
                metric = self.study.best_trial.params['top_path_metric'],
                N = 5
                # fit = self.study.best_trial.params['fit'],
                # it = self.study.best_trial.params['it'],
                # limit = self.study.best_trial.params['limit']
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
    # loading the datasets list
    with open(os.path.join(configs.folders.processed_data, 'datasets_to_use.yaml'), 'r') as f:
        ds_list = yaml.safe_load(f)
    args = parse_args()

    if args.dataset != 'all':
        if args.dataset in ds_list:
            ds_list = [args.dataset]
        else:
            raise ValueError(f"Dataset {args.dataset} not found in the list of datasets to use. Please check the name and try again.")

    for ds_name in tqdm.tqdm(ds_list):

        # Check if we already have an optimisation for this dataset, and if so, skip it
        opt_folder = os.path.join(configs.folders.optimisations, 'exp_module', ds_name.lower())
        if os.path.exists(opt_folder):
            tqdm.tqdm.write(f"Optimisation for dataset {ds_name} already exists, skipping...")
            continue

        optimiser = OptimiseModel(dataset_name = ds_name)
        optimiser.run_optimisation(n_trials = configs.explainability_opt_configs.n_trials if hasattr(configs.explainability_opt_configs, 'n_trials') else 200)
        optimiser.store_opt_results(opt_name = ds_name, store_params = True)

        tqdm.tqdm.write(f"\n\nFinished optimisation for dataset: {ds_name}. Best score: {optimiser.study.best_value} with hyperparams: {optimiser.study.best_trial.params}\n\n")