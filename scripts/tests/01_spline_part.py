"""
    Script dedicated to creating the splines for each of the datasets and models that we have previously tested. Each of these combinations will have its own "optimised" splines!
"""

import numpy as np
import tqdm
import os
import yaml
from ts_approx.utils import load_configs, base_bb_models
from ts_approx.plotting import Plots
plots = Plots()
from munch import Munch
import joblib
import argparse
from ts_approx.spline_opt import run_optimisation

configs = load_configs()

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", help = "Name of the experiment where the optimised hyperparameters are stored", default = 'all')
    parser.add_argument("-d", "--dataset", help = "Whether to use a specific dataset or all", default = 'all')
    return parser.parse_args()

args = parse_args()
base_model = base_bb_models(seed = int(configs.general_configs.seed))

# Some initial configs based on the given arguments
if args.dataset == 'all':
    with open(os.path.join(configs.folders.processed_data, 'datasets_to_use.yaml'), 'r') as f:
        ds_list = yaml.safe_load(f)
else:
    ds_list = [args.dataset]

if args.model == 'all':
    model_list = list(base_model.keys())
else:
    if args.model not in base_model.keys():
        raise ValueError(f"Model {args.model} is not in the list of available models: {list(base_model.keys())}")
    model_list = [args.model]


if __name__ == '__main__':

    for ds_name in tqdm.tqdm(ds_list, desc = 'Dataset'):

        results_path = os.path.join(configs.folders.results, 'spline_part', ds_name.lower())
        os.makedirs(results_path, exist_ok = True)

        # Load our previously calculated overall info + the synthetic dataset
        overall_info = joblib.load(os.path.join(configs.folders.results, 'explanation_part', ds_name.lower(), 'overall_info.joblib'))
        synthetic_data = np.load(os.path.join(configs.folders.results, 'explanation_part', ds_name.lower(), 'synthetic_dataset.npz'))
        synth_data = synthetic_data['synthX']
        
        spline_info = Munch()       
        for model_name in tqdm.tqdm(model_list, desc = 'Model'):
            spline_info_aux = run_optimisation(overall_info = overall_info[model_name], data = synth_data, 
                                               n_trials = int(configs.spline_opt_configs.n_trials), 
                                               patience = int(configs.spline_opt_configs.patience))
            spline_info[model_name] = spline_info_aux
            
            tqdm.tqdm.write(f"\n\nFinished spline optimisation for dataset {ds_name} and model {model_name}. Best hyperparameters for each group can be found in the stored spline_info dictionary.\n\n")

        # Store the spline info
        joblib.dump(spline_info, os.path.join(configs.folders.results, 'spline_part', ds_name.lower(), 'spline_info.joblib'))

        