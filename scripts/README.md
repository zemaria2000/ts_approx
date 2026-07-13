### Scripts folder structure

```
.
├── scripts/   
├──── optimisations/            
├────── 00_ae_optimisation.py               # optimisation for the autoencoders 
├────── 01_define_datasets.py               # optimisation for the overall framework (for the Rocket classifier)
├──── paramteric_tests/
├────── parameteric_ds_sizes_times.py       # parametric test for processing times x latent space dimension x number of samples
├────── parameteric_ds_sizes.py             # parametric test to assess coverage of multiple datasets with different number of samples and latent space dims
├──── tests/
├────── 00_explanation_part.py              # evaluate all modules from synth ds generation up to prototype generation (multiple bb models)
├────── 01_spline_part.py                   # create all splines for all prototype groups (includes optimisation) (multiple bb models)
├────── 02_class_analysis.py                # analysis script for class balance (real and synthetic datasets + prototype groups) (multiple bb models)
├────── 03_smape_analysis.py                # analysis script for SMAPE in multiple scenarios (multiple bb models)
├────── 04_spline_classifier_analysis.py    # analysis script for creating a classifier based on the splines (multiple bb models)
├────── 05_ae_reconstruction.py             # analysis script for the AE reconstruction error for all datasets available
├──── 00_preprocessing.py                   # pre-processing script (ran once at the beginning of the project)
├──── 01_define_datasets.py                 # script that filters out unwanted datasets
├──── clear_folders.py                      # auxiliary script to clear folders (if we wish so)
├──── plotting.py                           # plotting script for all results previously gotten
├──── store_experiment.py                   # if we want to store our experiment for later analysis
└── run_scripts.sh                          # bash script to run all at once