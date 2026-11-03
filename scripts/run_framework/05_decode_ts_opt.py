"""
    Script that optimises the proposed framework up to prototype generation. Uses the ess_opt dataset.
"""

import optuna
from decode_ts.utils import load_configs, get_logger, set_global_seed, handle_args
import argparse
import warnings
warnings.filterwarnings("ignore", module="sklearn")
from decode_ts.opt.exp_module import DecodeTSOpt

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--seed", type=int, required=True, help = "Seed for reproducibility")
    parser.add_argument("-d", "--dataset", nargs = '+', help = "Whether to use a specific dataset or all", default = ['all'], type = str)

    return parser.parse_args()


if __name__ == '__main__':

    args = parse_args()
    set_global_seed(args.seed)

    # initial configs
    configs = load_configs()
    logger = get_logger(__file__, logs_dir = configs.folders.logs)

    # handle args
    args = handle_args(args = args, configs = configs)

    logger.info(f"Script started with seed: {args.seed}")

    for ds_name in args.dataset:  

        optimiser = DecodeTSOpt(dataset_name = ds_name, seed = args.seed, logger = logger)
        logger.info(f"Starting optimisation for dataset {ds_name} using the best performing model {optimiser.model_name}")

        optimiser.run_optimisation(n_trials = int(configs.explainability_opt_configs.n_trials),
                                   patience = int(configs.explainability_opt_configs.patience)
        )
        optimiser.store_opt_results(store_params = True)

        logger.info(f"Finished optimisation for dataset {ds_name} using the best performing model {optimiser.model_name}")

    logger.info(f"Script finished for seed: {args.seed}\n\n\n\n")

