import optuna
optuna.logging.set_verbosity(optuna.logging.INFO)
from ts_approx.utils import load_configs, set_global_seed, get_logger, handle_args
from ts_approx.optimise.ae import AEOpt
import tqdm
import argparse
import warnings
warnings.filterwarnings("ignore", module="sklearn")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--seed", type=int, required=True, help = "Seed for reproducibility")
    parser.add_argument("-d", "--dataset", nargs = '+', help = "Whether to use a specific dataset or all", default = ['all'], type = str)

    return parser.parse_args()


if __name__ == '__main__':

    args = parse_args()
    set_global_seed(args.seed)

    # general configs
    configs = load_configs()

    args = handle_args(args = args, configs = configs)

    fit_configs = dict(
        epochs = configs.ae_opt_configs.epochs,
        patience = configs.ae_opt_configs.patience,
        validation_split = configs.ae_opt_configs.validation_split
    )

    logger = get_logger(__file__, logs_dir = configs.folders.logs)
    logger.info(f"Script started with seed: {args.seed}")

    for ds_name in tqdm.tqdm(args.dataset, desc = 'Dataset'):

        logger.info(f"Starting autoencoder optimisation for dataset: {ds_name}")

        # instantiate the optimiser
        optimiser = AEOpt(dataset_name = ds_name,
                          seed = args.seed,
                          **fit_configs
                          )
        optimiser.run_optimisation(n_trials = configs.ae_opt_configs.n_trials)
        optimiser.store_opt_results(store_params = True)

        logger.info(f"Finished autoencoder optimisation for dataset: {ds_name}. Results stored at: {optimiser.results_path}")

    logger.info("Script finished\n\n\n\n")


