#!/bin/bash

set -euo pipefail

seeds=(5 23 47 71 97)   # seeds=(42 123 etc)
yaml_file="data/final_datasets.yaml"

script_pipeline=(
    "scripts/run_framework/01_pre_process.py"
    "scripts/run_framework/02_baseline_fitting.py"
    "scripts/run_framework/03_ae_opt.py"
    "scripts/run_framework/04_expanded_set_gen.py"
    "scripts/run_framework/05_decode_ts_opt.py"
    "scripts/run_framework/06_create_proto_groups.py"
    "scripts/run_framework/07_test_proto_groups.py"
    "scripts/run_framework/08_spline_opt.py"
    "scripts/run_framework/09_build_group_prototype_representations.py"
)

# dataset="italypowerdemand"

# for seed in "${seeds[@]}"; do

#     for script in "${script_pipeline[@]}"; do
#         echo "Running $script with seed $seed and dataset $dataset"
#         python "$script" -s "$seed" -d "$dataset"
#     done

# done


for seed in "${seeds[@]}"; do
    mapfile -t datasets < <(
        python -c "import yaml; print('\n'.join(yaml.safe_load(open('$yaml_file'))))"
    )
    # datasets=("meat" "cbf" "arrowhead" "italypowerdemand" "wine")
    for dataset in "${datasets[@]}"; do
        for script in "${script_pipeline[@]}"; do
            echo "Running $script with seed $seed and dataset $dataset"
            python "$script" -s "$seed" -d "$dataset"
        done
    done
done