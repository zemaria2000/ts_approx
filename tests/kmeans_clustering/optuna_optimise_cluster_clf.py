"""
    Script where I will aim to test the optimisation of the cluster-based classifier using optuna
"""

import numpy as np
import pandas as pd
import os
from datetime import datetime
import yaml
from sklearn import metrics
import optuna
from ts_approx.utils import load_configs, make_serializable
from ts_approx.tree_approx import SplineSegment
from ts_approx.cluster import ClusterTimeSeriesClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from copy import deepcopy
from munch import Munch


##################################################
################# SOME FUNCTIONS #################
##################################################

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


class OptunaOpt:

    def __init__(self, X, y, 
                 seed: int = 42, 
                 obj_function: str = 'matthews_corrcoef',
                 obj_direction: str = 'maximize',
                 **cluster_class_kwargs):
        
        self.configs = load_configs()
        self.optX, self.valX, self.optY, self.valY = train_test_split(X, y, test_size = 0.1, random_state = seed, stratify = y)
        self.seed = seed
        self.study = None
        self.obj_direction = obj_direction
        # Obtain the objective function, that should be compatible to sklearn
        if obj_function is not None:
            self.obj_function_name = obj_function.strip().lower().replace(" ", "_") # NOTE: Check the compatible name in https://scikit-learn.org/stable/modules/model_evaluation.html
        else:
            self.obj_function_name = 'matthews_corrcoef'
        self.obj_function = getattr(metrics, self.obj_function_name)

        self.cluster_class_kwargs = cluster_class_kwargs
        # # Create our original cluster classifier
        # self.cluster = ClusterTimeSeriesClassifier(X = self.optX, y = self.optY)
        # self.cluster.create_clusters(**cluster_class_kwargs)
        np.random.seed(seed)

    # Function to generate the hyperparameters for the optuna optimisation
    def generate_hyperparameters(self, trial):

        # Set 0 - Cluster sizes
        n_clusters = trial.suggest_int('n_clusters', 2, 6)
        min_samples_per_cluster = trial.suggest_int('min_samples_per_cluster', 5, 20)

        # Set 1 of hyperparams - Linear Segmentation
        max_depth = trial.suggest_int('max_depth', 2, 5)
        min_segment_len = trial.suggest_int('min_segment_len', int(self.optX.shape[1]*0.1), int(self.optX.shape[1]*0.25))   # NOTE: making it dependent on the length of the time series, making it between 10% and 25% of the time series original size!!
        # trial.set_user_attr('min_segment_len', min_segment_len)  # Store the actual segment length as a user attribute in the trial
        criterium = 'rdp'
        trial.set_user_attr('criterium', criterium)
        min_diff = float(trial.suggest_categorical('min_diff', [0.0001, 0.001, 0.01]))

        # Set 2 of hyperparams - Spline Creation
        max_degree = 4
        trial.set_user_attr('max_degree', max_degree)
        perf_criterium = trial.suggest_categorical('perf_criterium', ['mse', 'mae', 'rmse'])
        comp_criterium = trial.suggest_categorical('comp_criterium', ['lin_norm', 'quad_norm', 'ln'])
        comp_penalty_term = 0.05
        trial.set_user_attr('comp_penalty_term', comp_penalty_term)

        # Set 3 of hyperparams - Distance metric
        dist_metric = trial.suggest_categorical('dist_metric', ['euclidean', 'cosine', 'minkowski', 'sqeuclidean']) 

        # Create dicts with these hyperparams
        cluster_hyperparamse = {
            'n_clusters': n_clusters,
            'min_samples_per_cluster': min_samples_per_cluster
        }

        linear_seg_hyperparams = {
            'max_depth': max_depth,
            'min_segment_len': min_segment_len,
            'criterium': criterium,
            'min_diff': min_diff
        }
        spline_hyperparams = {
            'max_degree': max_degree,
            'perf_criterium': perf_criterium,
            'comp_criterium': comp_criterium,
            'comp_penalty_term': comp_penalty_term
        }
        other_hyperparams = {
            'dist_metric': dist_metric
        }

        return {'clustering': cluster_hyperparamse, 'linear_seg': linear_seg_hyperparams, 'spline': spline_hyperparams, 'other': other_hyperparams}
    

    # Objective function for the optimiser
    def objective(self, trial):

        # Generate hyperparams for this trial
        hyperparams = self.generate_hyperparameters(trial)
        clustering_hyperparams = hyperparams['clustering']
        linear_seg_hyperparams = hyperparams['linear_seg']
        spline_hyperparams = hyperparams['spline']
        other_hyperparams = hyperparams['other']
        # Create a deepcopy of our original cluster classifier to fit with the new hyperparams
        # cluster_class = deepcopy(self.cluster)
        try:
            cluster = ClusterTimeSeriesClassifier(X = self.optX, y = self.optY)
            cluster.create_clusters(**clustering_hyperparams)
            cluster_clf = cluster.Classifier(cluster)
            # Fit our classifier and make the predictions
            cluster_clf.fit_classifier(linear_seg_configs = linear_seg_hyperparams, 
                                    spline_configs = spline_hyperparams)
            spline_preds = cluster_clf.spline_predict()
            y_pred = cluster_clf.predict(spline_preds = spline_preds,
                                        X = self.valX,
                                        metric = other_hyperparams['dist_metric'],
                                        return_distances = False)
            # Calculate the metric used for the optimisation
            score = self.obj_function(y_true = self.valY, y_pred = y_pred)

            del cluster, cluster_clf
        
        except Exception as e:
            print(f"Error in trial {trial.number} with hyperparams {hyperparams}: {e}")
            score = -1e8 if self.obj_direction == 'maximize' else 1e8  # Assign worst possible score on error

        return score


    # Function to run the optimisation
    def run_optimisation(self,
                         n_trials: int = 20):
        
        self.study = optuna.create_study(direction = self.obj_direction,
                                         sampler = optuna.samplers.TPESampler(seed = self.seed, warn_independent_sampling = False),
                                         pruner = optuna.pruners.MedianPruner(n_startup_trials = 20, n_warmup_steps = 1, interval_steps = 5),
                                         load_if_exists = False)
        self.study.optimize(self.objective, 
                            n_trials = n_trials,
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
        # Other important params
        other_params = {'obj_function': self.obj_function_name, 'opt_direction': self.obj_direction}
        for i, trial in enumerate(self.study.trials):
            df = pd.concat([df, pd.concat([pd.DataFrame(trial.params, index = [i]), pd.DataFrame([trial.user_attrs], index = [i]), pd.DataFrame(other_params, index = [i]), pd.DataFrame({'test_score': trial.value}, index = [i])], axis = 1)], axis = 0)
        cols_to_delete = [col for col in df.columns if 'aux' in col]
        df.drop(columns = cols_to_delete, inplace = True)
        df = df.sort_values(by = 'test_score', ascending = False if self.obj_direction == 'maximize' else True)
        df.reset_index(drop = False, inplace = True)
        df.rename(columns = {'index': 'trial_no'}, inplace = True)

        # Storing the df in the specific folder
        target_folder_name = os.path.join(self.configs.folders.optimisations, opt_name if opt_name is not None else datetime.now().strftime("%Y-%m-%d %H-%M-%S"))
        os.makedirs(target_folder_name, exist_ok = True)
        df.to_csv(os.path.join(target_folder_name, 'opt_results.csv'))

        # Building a plot also with optimisation history
        fig = optuna.visualization.plot_optimization_history(self.study)
        fig.write_image(os.path.join(target_folder_name, 'opt_history.pdf'))

        # Storing the yaml with main information
        if store_params:
            store_hyperparams = Munch()
            store_hyperparams.final_res = np.round(df.loc[0, 'test_score'], 3)
            store_hyperparams.opt_metric = str(self.obj_function_name)
            # Storing the best hyperparams (with some cleaning to avoid auxiliary optimisation params)
            params_keys = self.study.best_trial.params.keys()
            study_best_params = self.study.best_trial.params 
            for key in list(params_keys):
                if 'aux' in key:
                    del study_best_params[key]
            # Adding user attributes
            user_attrs = self.study.best_trial.user_attrs
            # del user_attrs['train_score']
            study_best_params.update(user_attrs)
            store_hyperparams.hyperparams = Munch(study_best_params)   
            if 'error' in store_hyperparams.hyperparams:
                del store_hyperparams.hyperparams['error'] 
            # Storing hyperparams under 3 groups: cluster hyperparams - n_clusters + min_samples_per_cluster, linear segmentation hyperparams - max_depth + min_segment_len + criterium + min_diff, spline hyperparams - max_degree + perf_criterium + comp_criterium + comp_penalty_term, other hyperparams - dist_metric       
            store_hyperparams.cluster_hyperparams = Munch({key: value for key, value in store_hyperparams.hyperparams.items() if key in ['n_clusters', 'min_samples_per_cluster']})
            store_hyperparams.linear_seg_hyperparams = Munch({key: value for key, value in store_hyperparams.hyperparams.items() if key in ['max_depth', 'min_segment_len', 'criterium', 'min_diff']})
            store_hyperparams.spline_hyperparams = Munch({key: value for key, value in store_hyperparams.hyperparams.items() if key in ['max_degree', 'perf_criterium', 'comp_criterium', 'comp_penalty_term']})
            store_hyperparams.other_hyperparams = Munch({key: value for key, value in store_hyperparams.hyperparams.items() if key in ['dist_metric']})
            store_hyperparams.pop('hyperparams')
            store_hyperparams_dict = store_hyperparams.toDict()
            store_hyperparams_dict = make_serializable(store_hyperparams_dict)
            with open(os.path.join(target_folder_name, "hyperparams.yaml"), "w") as f:
                yaml.safe_dump(store_hyperparams_dict, f, sort_keys = False)    



if __name__ == '__main__':

    SEED = 42
    configs = load_configs()
    
    for ds_name in ['CBF', 'ECG200', 'ECG5000', 'FaceFour', 'GunPoint', 'ItalyPowerDemand', 'SonyAIBORobotSurface1', 'SyntheticControl']:

        # 1. LOAD THE DATA 
        train_df = pd.read_csv(os.path.join(configs.folders.data, ds_name, f'{ds_name}_TRAIN.tsv'), sep = '\t', header = None)
        test_df = pd.read_csv(os.path.join(configs.folders.data, ds_name, f'{ds_name}_TEST.tsv'), sep = '\t', header = None)
        data = np.concatenate((train_df.iloc[:, 1:].values, test_df.iloc[:, 1:].values), axis = 0)
        labels = np.concatenate((train_df.iloc[:, 0].values, test_df.iloc[:, 0].values), axis = 0)

        # 2. QUICK DATA PROCESSING
        le = LabelEncoder()
        labels = le.fit_transform(labels)
        X, testX, y, testY = train_test_split(data, labels, test_size = 0.15, random_state = SEED, stratify = labels)

        # 3. RUN THE OPTIMISATION
        optuna_opt = OptunaOpt(X, y, seed = SEED, obj_function = 'matthews_corrcoef', obj_direction = 'maximize', n_clusters = 4, min_samples_per_cluster = 10)
        optuna_opt.run_optimisation(n_trials = 10)
        optuna_opt.store_opt_results(opt_name = ds_name, store_params = True)
