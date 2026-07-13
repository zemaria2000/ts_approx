"""
    Based on the performance of the black-box classifier on the datasets, we should filter our target datasets for the experiments...
"""

import pandas as pd
import yaml
from ts_approx.utils import load_configs, load_processed_data
from sklearn.metrics import matthews_corrcoef as MCC
import tqdm
import os
from sktime.classification.kernel_based import RocketClassifier


def _load_ds_info():

    configs = load_configs()

    # Loading the df with information about the datasets
    ds_info = pd.read_excel("/c/users/testuser/Desktop/DataSummary.xlsx")   # NOTE: when working in the workstation
    # Processing the info df
    target_cols = ['Name', 'Train ', 'Test ', 'Class', 'Length']
    df = ds_info[target_cols]
    df['Total Samples'] = df['Train '] + df['Test ']
    # Remove datasets that have varied length
    df = df[df['Length'] != 'Vary']
    df['Length'] = df['Length'].astype(int)

    return df


def _test_bb_classifier(ds_name, **kwargs):
    """
        Function to test the performance of a black-box classifier
    """

    configs = load_configs()
    # load data
    _, _, trainX, trainY, testX, testY = load_processed_data(ds_name, configs.folders.processed_data)
    # bb-model
    model = RocketClassifier(rocket_transform = 'minirocket',
                              random_state = configs.general_configs.seed,
                              **kwargs)
    model.fit(trainX, trainY)
    # predict + evaluate
    preds = model.predict(testX)
    mcc_score = MCC(testY, preds)
    return mcc_score


def main():

    configs = load_configs()
    data_path = configs.folders.data
    results_path = os.path.join(configs.folders.results, 'ds_definition')
    os.makedirs(results_path, exist_ok = True)

    # 1. Assess performance across datasets
    ds_list = os.listdir(data_path)
    ds_performance = dict()
    tqdm.tqdm.write("Evaluating black-box classifier performance across datasets...")
    for ds in tqdm.tqdm(ds_list):
        # evaluate bb classifier
        mcc_score = _test_bb_classifier(ds)
        ds_performance[ds] = mcc_score
        tqdm.tqdm.write(f'Dataset: {ds} - MCC: {mcc_score}')
    
    # 2. Filter datasets based on performance and other criteria
    # loading the information about the datasets
    ds_info = _load_ds_info()
    ds_info['Performance'] = ds_info['Name'].map(ds_performance)

    # filtering datasets on several criteria
    filters = (ds_info['Class'] <= 5) & \
              (ds_info['Total Samples'] >= 100) & (ds_info['Total Samples'] <= 100000) & \
              (ds_info['Length'] <= 500) & \
              (ds_info['Performance'] >= 0.8)
    ds_info['Selected'] = filters.astype(int)   
    
    # Storing info about the datasets to be used + their performance
    ds_to_use = ds_info[filters]['Name'].tolist()
    ds_to_use = [ds.lower() for ds in ds_to_use]

    # Manual filtering of some additional datasets (that are throwing some problems in the experiments)
    ds_to_use = [ds for ds in ds_to_use if ds not in ['meat', 'shapeletsim', 'trace', 'wine']]

    ds_info.to_csv(os.path.join(results_path, 'dataset_selection_info.csv'), index = False)
    with open(os.path.join(configs.folders.processed_data, 'datasets_to_use.yaml'), 'w') as f:
        yaml.dump(ds_to_use, f)

    print(f'\nDataset selection completed with a total of {len(ds_to_use)} datasets selected for the experiments. Those are: {ds_to_use}')



if __name__ == '__main__':
    main()

