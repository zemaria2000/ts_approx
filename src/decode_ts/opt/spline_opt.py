

import numpy as np
import tqdm
from decode_ts.tree_approx import SplineSegment
from decode_ts.utils import load_configs
import optuna
from munch import Munch
import argparse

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


class OptimiseSplines:

    def __init__(self, 
                 samples: np.ndarray,
                 seed: int):
        """  
            Args:
                - dataset_name (str): name of the dataset being used
        """
        self.configs = load_configs()
        self.samples = samples
        self.seed = seed

    def generate_hyperparams(self, trial):
        """
            Function to optimise the hyperparameters for the spline approximation (optimisable parameters can be seen in the configs file). They can be separated into 2 main groups - lin_seg_params and spline_params, which are the ones related to the linear segmentation and the spline fitting, respectively.
        """

        # 1. Linear segmentation hyperparams
        max_depth = trial.suggest_int('max_depth', 2, 20, step = 2)
        min_segment_len = trial.suggest_int('min_segment_len', max(3, self.samples.shape[1]//20), self.samples.shape[1]//3, step = 1)  # NOTE: upper bound is 1/3 of the number of timesteps, to avoid having segments that are too long and that would just end up being a linear fit of the whole path. Lower bound is either 3 or len/20, whichever is higher, to avoid segments that are too short and may lead to over-segmentation
        criterium = trial.suggest_categorical('criterium', ['rdp'])
        min_diff = trial.suggest_categorical('min_diff', [0.0001, 0.001, 0.005, 0.01, 0.05])

        # 2. Spline fitting hyperparams
        max_degree = trial.suggest_int('max_degree', 2, 5, step = 1)
        perf_criterium = trial.suggest_categorical('perf_criterium', ['mae', 'mse', 'rmse'])
        comp_criterium = trial.suggest_categorical('comp_criterium', ['lin', 'lin_norm', 'quad', 'quad_norm', 'ln', 'exp'])
        comp_penalty_term = trial.suggest_categorical('comp_penalty_term', [0.01, 0.05, 0.1, 0.25, 0.5])

        lin_seg_params = dict(max_depth = max_depth, min_segment_len = min_segment_len, criterium = criterium, min_diff = float(min_diff))
        spline_params = dict(max_degree = max_degree, perf_criterium = perf_criterium, comp_criterium = comp_criterium, comp_penalty_term = float(comp_penalty_term))

        return lin_seg_params, spline_params


    def objective(self, trial):
        """
            Objective function to evaluate our optimisation attempt
        """
        lin_seg_params, spline_params = self.generate_hyperparams(trial)

        try:
            
            spline_seg = SplineSegment(original_data = self.samples)
            # Linear segmentation
            spline_seg.define_split_points(**lin_seg_params)
            # Spline fitting
            spline_seg.create_splines(**spline_params)
            # predicting
            preds = spline_seg.predict()

            # Evaluate the performance of the fitted spline - for now, we will just use the mean absolute error
            mae = np.mean(np.abs(self.samples - preds[None, :]))
            return mae

        except Exception as e:
            trial.set_user_attr("error", str(e))
            return 1e8


        
def run_optimisation(explanation_info,
                     data,
                     seed: int,
                     logger = None,
                     **kwargs):
    """  
        Running the optimisation in a customised way
        Args:
            - explanation_info: the information regarding the dataset being used, including the samples, labels, and previously defined groups
    """

    spline_info = Munch()
    
    # We need to run the optimisation for each class + for each group of prototypes in that class
    for group_combo in tqdm.tqdm(explanation_info.keys(), leave = False, desc = 'Optimising splines for each group'):   
        if logger is not None:
            logger.info(f"Optimising splines for group {group_combo} with {len(explanation_info[group_combo].sample_idxs)} samples")
            
        group_data = data[explanation_info[group_combo].sample_idxs]
        labels = explanation_info[group_combo].group_labels
        spline_info[group_combo] = Munch()
        for sample_group in tqdm.tqdm(np.unique(labels), leave = False, desc = 'Optimising splines for each sample group'):
            spline_info[group_combo][sample_group] = Munch()
            # Choose the samples corresponding to the specific group
            group_samples = group_data[labels == sample_group]
            # NOTE: to prevent that a group has to many samples, we will use a maximum of 1000 samples for the optimisation process. If the group has less than 1000 samples, we will use all of them. If it has more than 1000 samples, we will randomly sample 1000 of them.
            if group_samples.shape[0] > 5000:
                np.random.seed(kwargs.get('seed', 42))
                group_samples = group_samples[np.random.choice(group_samples.shape[0], 1000, replace = False)]
            # Instantiate an optimiser
            opt = OptimiseSplines(samples = group_samples, seed = seed)
            # Run optimisations
            study = optuna.create_study(
                direction = 'minimize', 
                sampler = optuna.samplers.TPESampler(seed = seed, warn_independent_sampling = False),
                load_if_exists = False
                )
            study.optimize(opt.objective, 
                        n_trials = kwargs.get('n_trials', 200),
                        n_jobs = 1, 
                        callbacks = [EarlyStoppingCallback(patience = kwargs.get('patience', 50))])

            # Extract the best hyperparams + corresponding spline segment
            best_trial = study.best_trial
            best_lin_seg_params, best_spline_params = opt.generate_hyperparams(best_trial)
            spline_params = Munch(lin_seg_params = best_lin_seg_params, spline_params = best_spline_params)
            # create the spline segment with the best hyperparams
            best_spline_seg = SplineSegment(original_data = group_samples)
            best_spline_seg.define_split_points(**best_lin_seg_params)
            best_spline_seg.create_splines(**best_spline_params)

            # Store the results
            spline_info[group_combo][sample_group].hyperparams = spline_params
            # spline_info[group_combo][sample_group].spline_segment = best_spline_seg
            # spline_info[group_combo][sample_group].study = study

            del study, opt

        logger.info(f"Finished optimising splines for group {group_combo}")
        
    return spline_info