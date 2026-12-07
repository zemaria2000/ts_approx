
from decode_ts.utils import load_processed_data, load_configs, decode_data, load_configs
import joblib
from keras.models import load_model
import os
import matplotlib.pyplot as plt
import seaborn as sns
from decode_ts.plotting import Plots
plots = Plots()
import numpy as np

configs = load_configs()
target_ds = 'shapeletsim'
seed = 5
target_model = 'rocket'
target_fig_path = os.path.join(configs.folders.figures, '01_ae_reconstruction')
TARGET_REP = 'median'

# black-box + ae models
bb_model = joblib.load(os.path.join(configs.folders.models, target_ds.lower(), f"seed_{seed}", f"{target_model}.joblib"))
ae_model = load_model(os.path.join(configs.folders.models, target_ds.lower(), f"seed_{seed}", 'autoencoder.keras'))
decoder = ae_model.get_layer('decoder')
# real data + sobol test set
_, _, trainX, trainY, testX, testY = load_processed_data(ds_name = target_ds, seed = seed, processed_data_path = configs.folders.data)
sobol_encodedX = np.load(os.path.join(configs.folders.data, target_ds.lower(), f"seed_{seed}", f'sobol_encoded_dataset.npy'))
sobolX = decode_data(decoder, sobol_encodedX)
# predictions, on real and sobol sets, for the decode approach
real_decode_ts_preds = joblib.load(os.path.join(configs.folders.results, "decode_ts_predictions", target_ds.lower(), f"seed_{seed}", "real_info.joblib"))[target_model]
sobol_decode_ts_preds = joblib.load(os.path.join(configs.folders.results, "decode_ts_predictions", target_ds.lower(), f"seed_{seed}", "sobol_info.joblib"))[target_model]
ess_fit_preds = joblib.load(os.path.join(configs.folders.results, 'decode_ts_predictions', target_ds.lower(), f"seed_{seed}", f"ess_fit_info.joblib"))[target_model]
# decode_ts explanation model
decode_ts = joblib.load(os.path.join(configs.folders.models, target_ds.lower(), f"seed_{seed}", "decode_ts", f"decode_ts_model.joblib"))
decode_ts_model = decode_ts[target_model]
# representations, namely the spline hyperparameters
real_representations = joblib.load(os.path.join(configs.folders.results, 'prototype_representations', target_ds.lower(), f"seed_{seed}", f"real_representations.joblib"))[target_model]
sobol_representations = joblib.load(os.path.join(configs.folders.results, 'prototype_representations', target_ds.lower(), f"seed_{seed}", f"sobol_representations.joblib"))[target_model]

# Plotting a reconstructed sample from the AE model
reconstructions = ae_model.predict(trainX)
random_idx = 99

fig, ax = plt.subplots(figsize = (8, 4))
ax.plot(trainX[random_idx], label = 'Original', color = plots.palettes.custom_palette[0], alpha = 0.7, linewidth = 1)
ax.plot(reconstructions[random_idx], label = 'Reconstruction', color = plots.palettes.custom_palette[2], linewidth = 1)
# ax.set_title(f'Sample {random_idx} - Class {trainY[random_idx]}')
ax.legend()
ax.set_xlabel('Time-steps')
ax.set_ylabel('Value')
ax.set_ylim([-3.1, 3.1])
plt.tight_layout()    
fig.savefig(os.path.join(target_fig_path, f'ae_reconstruction_sample_shapeletsim.pdf'), dpi = 300, bbox_inches='tight')


# Plotting a prototype representation
class_combo = '(1,)'
    
# Retrieving the key information for the class - for synthetic and real dataset
# Synth dataset
y_bins = decode_ts_model[class_combo].y_bins
sobol_combo_group_labels = sobol_decode_ts_preds[class_combo].group_labels
sobol_original_group_labels = len(np.unique(ess_fit_preds[class_combo]['group_labels']))
sobol_combo_samples_idx = sobol_decode_ts_preds[class_combo].sample_idxs
sobol_combo_samples = sobolX[sobol_combo_samples_idx]
base_paths = decode_ts_model[class_combo].base_paths

plot_representations = sobol_representations[class_combo][TARGET_REP]

# Sobol dataset grouping plot
bin_centers = 0.5 * (y_bins[:-1] + y_bins[1:])
fig, ax = plt.subplots(figsize = (8, 4))
label = 0
# Retrieve samples + spline predictions
group_samples = sobol_combo_samples[sobol_combo_group_labels == label]
# NOTE: only plotting a max number of samples for visualisation purposes... otherwise it would just overcrowd the graph and make it way to heavy!
if group_samples.shape[0] > 200:
    from sklearn.metrics import mean_absolute_error
    # Choosing the 200 samples with the closest MAE to the corresponding representation path (medoid) for visualisation purposes
    group_samples_mae = mean_absolute_error(group_samples, np.tile(plot_representations[label], (group_samples.shape[0], 1)), multioutput = 'raw_values')
    group_samples = group_samples[np.argsort(group_samples_mae)[:200]]
# Plot each sample
for i, sample in enumerate(group_samples):
    try:
        ax.plot(sample, color = plots.palettes.blue_palette[i%8], alpha = 0.5, linewidth = 1)
    except:
        ax.plot(sample, color = plots.palettes.blue_palette[i%8], alpha = 0.5, linewidth = 1)

# Plot now the corresponding representation path
rep = plot_representations[label]
try:
    ax.plot(rep, color = 'red', linewidth = 0.5, label = 'Median')
except:
    ax.plot(rep, color = 'red', linewidth = 0.5, label = 'Median')
try: 
    # ax.set_title(f'Group {label} - Class Combo {class_combo}')
    ax.legend()
    # NOTE: This way, we can more clearly see the different groups and their corresponding base paths across classes
    # ax.set_ylim([synth_min - 0.1*(synth_max - synth_min), synth_max + 0.1*(synth_max - synth_min)])
    ax.set_ylabel('Value')
except:
    # ax.set_title(f'Group {label} - Class Combo {class_combo}')
    ax.legend()
    # ax.set_ylim([synth_min - 0.1*(synth_max - synth_min), synth_max + 0.1*(synth_max - synth_min)])
    ax.set_ylabel('Value')
ax.set_ylim([-3.1, 3.1])
ax.set_xlabel('Time-steps')

plt.tight_layout()
fig.savefig(os.path.join(target_fig_path, f'sobol_shapeletsim_median.pdf'), dpi = 300, bbox_inches='tight')