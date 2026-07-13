"""
    Script dedicated to computing the SMAPE values between the different generated splines and the samples from the synthetic datasets, for all models.
"""

import os
import numpy as np
import pandas as pd
from ts_approx.utils import load_configs, load_processed_data
from munch import Munch
import joblib
import tqdm
from ts_approx.metrics import smape

configs = load_configs()

# Dataset list
ds_list = [d for d in os.listdir(os.path.join(configs.folders.results, 'explanation_part'))]

synth_final_df = pd.DataFrame()
real_final_df = pd.DataFrame()

target_results_path = os.path.join(configs.folders.results, 'clf_comparison', 'smape_analysis')
os.makedirs(target_results_path, exist_ok = True)

if __name__ == '__main__':

    for ds_name in tqdm.tqdm(ds_list):
            
        #############################################################################################
        ############################ DATA LOADING AND OTHER PREPARATIONS ############################
        #############################################################################################

        # Synthetic data
        synthetic_data = np.load(os.path.join(configs.folders.results, 'explanation_part', ds_name.lower(), 'synthetic_dataset.npz'))
        synth_data = synthetic_data['synthX']

        # Real data
        real_data, real_labels, _, _, _, _ = load_processed_data(ds_name = ds_name.lower(), processed_data_path = configs.folders.processed_data)

        # Information dictionaries
        overall_info = joblib.load(os.path.join(configs.folders.results, 'explanation_part', ds_name.lower(), 'overall_info.joblib'))
        # spline_info = joblib.load(os.path.join(configs.folders.experiments, experiment_name, 'results', 'tests', ds_name.lower(), 'spline_info.joblib'))
        spline_info = joblib.load(os.path.join(configs.folders.results, 'spline_part', ds_name.lower(), 'spline_info.joblib'))

        overall_all_samples_class_group = Munch()
        overall_direct_smape_group = Munch()
        overall_inner_class_smape_group = Munch()
        overall_different_class_smape_group = Munch()

        real_overall_all_samples_class_group = Munch()
        real_overall_direct_smape_group = Munch()
        real_overall_inner_class_smape_group = Munch()
        real_overall_different_class_smape_group = Munch()

        #############################################################################
        #############################################################################
        ############################ ONLY SYNTHETIC DATA ############################
        #############################################################################
        #############################################################################


        for model_name in overall_info.keys():

            spline_info_aux = spline_info[model_name]
            overall_info_aux = overall_info[model_name]

            overall_all_samples_class_group[model_name] = Munch()
            overall_direct_smape_group[model_name] = Munch()
            overall_inner_class_smape_group[model_name] = Munch()
            overall_different_class_smape_group[model_name] = Munch()

            for group_combo in overall_info_aux.keys():

                # Selecting the specific group of samples 
                overall_all_samples_class_group[model_name][group_combo] = Munch()
                overall_direct_smape_group[model_name][group_combo] = Munch()
                overall_inner_class_smape_group[model_name][group_combo] = Munch()
                overall_different_class_smape_group[model_name][group_combo] = Munch()
                
                group_data = synth_data[overall_info_aux[group_combo].sample_idxs]
                labels = overall_info_aux[group_combo].group_labels

                all_samples_class_group = []    
                direct_smape_group = []
                inner_class_smape_group = []
                different_class_smape_group = []


                ############################################################################################
                ######################### 1. EACH SPLINE TO ALL SAMPLES FROM CLASS #########################
                ############################################################################################
                # NOTE: compute SMAPE between each group spline and the samples from that specific class (group_combo), regardless the group they belong to

                all_samples_class_smape = []
                for spline in spline_info_aux[group_combo].values():
                    spline_segment = spline.spline_segment
                    spline_pred = spline_segment.predict()
                    smape_val = smape(group_data, spline_pred)
                    all_samples_class_smape.append(smape_val)
                # Compute the average value for the smape values between each individual group and the samples from the other classes
                aux_avg_all_samples_class = np.mean(all_samples_class_smape) if len(all_samples_class_smape) > 0 else np.nan
                all_samples_class_group.append(aux_avg_all_samples_class)                


                ############################################################################################

                for sample_group in np.unique(labels):

                    # Spline for the specific group
                    spline = spline_info_aux[group_combo][sample_group].spline_segment
                    # spline predictions
                    spline_pred = spline.predict()      

            
                    ###################################################################
                    ######################### 2. DIRECT SMAPE #########################
                    ###################################################################
                    # NOTE: SMAPE between the spline and its group of base samples

                    # Identify the samples from the group
                    group_samples = group_data[labels == sample_group]
                    # Calculate the direct SMAPE value
                    direct_smape = smape(group_samples, spline_pred)
                    direct_smape_group.append(direct_smape)


                    ###################################################################
                    ###################### 3. INNER CLASS SMAPE #######################
                    ###################################################################
                    # NOTE: SMAPE between the spline and samples of the same class, but different group of prototypes
                    
                    aux_vals_inner_class = []
                    for sample_group_2 in np.unique(labels):
                        # Filter out the samples from the same class and group (we want same class, different groups to the current)
                        if sample_group_2 == sample_group:
                            continue
                        target_samples = group_data[labels == sample_group_2]
                        # Compute SMAPE between the spline and the samples from the same class but different group
                        inner_class_smape = smape(target_samples, spline_pred)
                        aux_vals_inner_class.append(inner_class_smape)
                    # Compute the average value for the smape values between each individual group and the remaining from the same class
                    aux_avg_inner = np.mean(aux_vals_inner_class) if len(aux_vals_inner_class) > 0 else np.nan
                    inner_class_smape_group.append(aux_avg_inner)   


                    ###################################################################
                    #################### 4. DIFFERENT CLASS SMAPE #####################
                    ###################################################################

                    aux_vals_different_class = []
                    for group_combo_2 in overall_info_aux.keys():
                        # Filter out the samples from the same group (class)
                        if group_combo_2 == group_combo:
                            continue
                        # Select all samples from that new group + their group labels
                        group_data_2 = synth_data[overall_info_aux[group_combo_2].sample_idxs]
                        # labels_2 = overall_info_aux[group_combo_2].group_labels
                        # for sample_group_2 in np.unique(labels_2):
                        #     target_samples = group_data_2[labels_2 == sample_group_2]
                        #     # Compute SMAPE between the spline and the samples from the different class
                        #     different_class_smape = smape(target_samples, spline_pred)
                        #     aux_vals_different_class.append(different_class_smape)
                        different_class_smape = smape(group_data_2, spline_pred)
                        aux_vals_different_class.append(different_class_smape)
                    # Compute the average value for the smape values between each individual group and the samples from the other classes
                    aux_avg_different_class = np.mean(aux_vals_different_class) if len(aux_vals_different_class) > 0 else np.nan
                    different_class_smape_group.append(aux_avg_different_class)


                # Putting the final results in the Munch dictionaries
                overall_all_samples_class_group[model_name][group_combo]['all'] = direct_smape_group
                overall_all_samples_class_group[model_name][group_combo]['avg'] = np.mean(direct_smape_group)
                overall_direct_smape_group[model_name][group_combo]['all'] = inner_class_smape_group
                overall_direct_smape_group[model_name][group_combo]['avg'] = np.mean(inner_class_smape_group)
                overall_inner_class_smape_group[model_name][group_combo]['all'] = different_class_smape_group
                overall_inner_class_smape_group[model_name][group_combo]['avg'] = np.mean(different_class_smape_group)
                overall_different_class_smape_group[model_name][group_combo]['all'] = all_samples_class_group 
                overall_different_class_smape_group[model_name][group_combo]['avg'] = np.mean(all_samples_class_group) 

                ############################################################################################


        df1, df2, df3, df4 = pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

        # Storing in dataframes
        for model_name in overall_info.keys():

            ##################################################################
            ######################### SYNTHETIC DATA #########################
            ##################################################################

            # Extracting the specific results
            aux_overall_all_samples_class_group = overall_all_samples_class_group[model_name]
            aux_overall_direct_smape_group = overall_direct_smape_group[model_name]
            aux_overall_inner_class_smape_group = overall_inner_class_smape_group[model_name]
            aux_overall_different_class_smape_group = overall_different_class_smape_group[model_name]
            all_samples_class_group = []    
            direct_smape_group = []
            inner_class_smape_group = []
            different_class_smape_group = []
            # Create auxiliary dataframes
            aux_df1 = pd.DataFrame(aux_overall_all_samples_class_group).loc['avg', :].to_frame().T
            aux_df2 = pd.DataFrame(aux_overall_direct_smape_group).loc['avg', :].to_frame().T
            aux_df3 = pd.DataFrame(aux_overall_inner_class_smape_group).loc['avg', :].to_frame().T
            aux_df4 = pd.DataFrame(aux_overall_different_class_smape_group).loc['avg', :].to_frame().T
            aux_df1.insert(column = 'model_name', value = model_name, loc = 0)
            aux_df2.insert(column = 'model_name', value = model_name, loc = 0)
            aux_df3.insert(column = 'model_name', value = model_name, loc = 0)
            aux_df4.insert(column = 'model_name', value = model_name, loc = 0)
            aux_df1.insert(column = 'dataset', value = ds_name, loc = 0)
            aux_df2.insert(column = 'dataset', value = ds_name, loc = 0)
            aux_df3.insert(column = 'dataset', value = ds_name, loc = 0)
            aux_df4.insert(column = 'dataset', value = ds_name, loc = 0)        
            aux_df1.insert(column = 'typology', value = 'all_samples_class_group', loc = 0)
            aux_df2.insert(column = 'typology', value = 'direct_smape_group', loc = 0)
            aux_df3.insert(column = 'typology', value = 'inner_class_smape_group', loc = 0)
            aux_df4.insert(column = 'typology', value = 'different_class_smape_group', loc = 0)

            # Concatenate the results for the three different SMAPE calculations
            df1 = pd.concat([df1, aux_df1], axis = 0)
            df2 = pd.concat([df2, aux_df2], axis = 0)
            df3 = pd.concat([df3, aux_df3], axis = 0)
            df4 = pd.concat([df4, aux_df4], axis = 0)



        # Concatenate the results for the three different SMAPE calculations
        aux_synth_final_df = pd.concat([df1, df2, df3, df4], axis = 0)
        synth_final_df = pd.concat([synth_final_df, aux_synth_final_df], axis = 0)

        synth_final_df.to_csv(os.path.join(target_results_path, 'smape_results_synth.csv'), index = True)

        tqdm.tqdm.write(f"Finished SMAPE synthetic analysis for dataset {ds_name}")



        #############################################################################
        #############################################################################
        ############################### ONLY REAL DATA ##############################
        #############################################################################
        #############################################################################


        for model_name in overall_info.keys():

            spline_info_aux = spline_info[model_name]
            overall_info_aux = overall_info[model_name]

            real_overall_all_samples_class_group[model_name] = Munch()
            real_overall_direct_smape_group[model_name] = Munch()
            real_overall_inner_class_smape_group[model_name] = Munch()
            real_overall_different_class_smape_group[model_name] = Munch()

            for group_combo in overall_info_aux.keys():

                # Selecting the specific group of samples 
                real_overall_all_samples_class_group[model_name][group_combo] = Munch()
                real_overall_direct_smape_group[model_name][group_combo] = Munch()
                real_overall_inner_class_smape_group[model_name][group_combo] = Munch()
                real_overall_different_class_smape_group[model_name][group_combo] = Munch()

                if hasattr(overall_info_aux[group_combo], 'real_data_info'):
                    
                    # Retreve the real data and group labels for this specific group (as given by the model)
                    real_group_data = real_data[overall_info_aux[group_combo].real_data_info.sample_idxs]
                    real_labels = overall_info_aux[group_combo].real_data_info.sample_groups                    
                    
                    all_samples_class_group = []    
                    direct_smape_group = []
                    inner_class_smape_group = []
                    different_class_smape_group = []

                    ############################################################################################
                    ######################### 1. EACH SPLINE TO ALL SAMPLES FROM CLASS #########################
                    ############################################################################################
                    # NOTE: compute SMAPE between each group spline and the samples from that specific class (group_combo), regardless the group they belong to

                    all_samples_class_smape = []
                    for spline in spline_info_aux[group_combo].values():
                        spline_segment = spline.spline_segment
                        spline_pred = spline_segment.predict()
                        smape_val = smape(real_group_data, spline_pred)
                        all_samples_class_smape.append(smape_val)
                    # Compute the average value for the smape values between each individual group and the samples from the other classes
                    aux_avg_all_samples_class = np.mean(all_samples_class_smape) if len(all_samples_class_smape) > 0 else np.nan
                    all_samples_class_group.append(aux_avg_all_samples_class)                       
                    
                    ############################################################################################

                    for sample_group in np.unique(real_labels):

                        # Spline for the specific group
                        spline = spline_info_aux[group_combo][sample_group].spline_segment
                        # spline predictions
                        spline_pred = spline.predict()      

                
                        ###################################################################
                        ######################### 2. DIRECT SMAPE #########################
                        ###################################################################
                        # NOTE: SMAPE between the spline and its group of base samples

                        # Identify the samples from the group
                        group_samples = real_group_data[real_labels == sample_group]
                        # Calculate the direct SMAPE value
                        direct_smape = smape(group_samples, spline_pred)
                        direct_smape_group.append(direct_smape)


                        ###################################################################
                        ###################### 3. INNER CLASS SMAPE #######################
                        ###################################################################
                        # NOTE: SMAPE between the spline and samples of the same class, but different group of prototypes
                        
                        aux_vals_inner_class = []
                        for sample_group_2 in np.unique(real_labels):
                            # Filter out the samples from the same class and group (we want same class, different groups to the current)
                            if sample_group_2 == sample_group:
                                continue
                            target_samples = real_group_data[real_labels == sample_group_2]
                            # Compute SMAPE between the spline and the samples from the same class but different group
                            inner_class_smape = smape(target_samples, spline_pred)
                            aux_vals_inner_class.append(inner_class_smape)
                        # Compute the average value for the smape values between each individual group and the remaining from the same class
                        aux_avg_inner = np.mean(aux_vals_inner_class) if len(aux_vals_inner_class) > 0 else np.nan
                        inner_class_smape_group.append(aux_avg_inner)   


                        ###################################################################
                        #################### 4. DIFFERENT CLASS SMAPE #####################
                        ###################################################################

                        aux_vals_different_class = []
                        for group_combo_2 in overall_info_aux.keys():
                            # Filter out the samples from the same group (class)
                            if group_combo_2 == group_combo:
                                continue
                            if hasattr(overall_info_aux[group_combo_2], 'real_data_info'):
                                # Retreve the real data and group labels for this specific group (as given by the model)
                                real_group_data_2 = real_data[overall_info_aux[group_combo_2].real_data_info.sample_idxs]
                                different_class_smape = smape(real_group_data_2, spline_pred)
                                aux_vals_different_class.append(different_class_smape)
                        # Compute the average value for the smape values between each individual group and the samples from the other classes
                        aux_avg_different_class = np.mean(aux_vals_different_class) if len(aux_vals_different_class) > 0 else np.nan
                        different_class_smape_group.append(aux_avg_different_class)


                    # Putting the final results in the Munch dictionaries
                    real_overall_all_samples_class_group[model_name][group_combo]['all'] = direct_smape_group
                    real_overall_all_samples_class_group[model_name][group_combo]['avg'] = np.mean(direct_smape_group)
                    real_overall_direct_smape_group[model_name][group_combo]['all'] = inner_class_smape_group
                    real_overall_direct_smape_group[model_name][group_combo]['avg'] = np.mean(inner_class_smape_group)
                    real_overall_inner_class_smape_group[model_name][group_combo]['all'] = different_class_smape_group
                    real_overall_inner_class_smape_group[model_name][group_combo]['avg'] = np.mean(different_class_smape_group)
                    real_overall_different_class_smape_group[model_name][group_combo]['all'] = all_samples_class_group 
                    real_overall_different_class_smape_group[model_name][group_combo]['avg'] = np.mean(all_samples_class_group) 

                    ############################################################################################                    
                    
                    pass
                
                else:
                    real_overall_all_samples_class_group[model_name][group_combo]['all'] = [np.nan]*len(np.unique(real_labels))
                    real_overall_all_samples_class_group[model_name][group_combo]['avg'] = np.nan                    
                    real_overall_direct_smape_group[model_name][group_combo]['all'] = [np.nan]*len(np.unique(real_labels))
                    real_overall_direct_smape_group[model_name][group_combo]['avg'] = np.nan 
                    real_overall_inner_class_smape_group[model_name][group_combo]['all'] = [np.nan]*len(np.unique(real_labels))
                    real_overall_inner_class_smape_group[model_name][group_combo]['avg'] = np.nan 
                    real_overall_different_class_smape_group[model_name][group_combo]['all'] = [np.nan]*len(np.unique(real_labels))
                    real_overall_different_class_smape_group[model_name][group_combo]['avg'] = np.nan                 

        df1, df2, df3, df4 = pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

        # Storing in dataframes
        for model_name in overall_info.keys():

            ##################################################################
            ######################### SYNTHETIC DATA #########################
            ##################################################################

            # Extracting the specific results
            aux_real_overall_all_samples_class_group = real_overall_all_samples_class_group[model_name]
            aux_real_overall_direct_smape_group = real_overall_direct_smape_group[model_name]
            aux_real_overall_inner_class_smape_group = real_overall_inner_class_smape_group[model_name]
            aux_real_overall_different_class_smape_group = real_overall_different_class_smape_group[model_name]

            # Create auxiliary dataframes
            aux_df1 = pd.DataFrame(aux_real_overall_all_samples_class_group).loc['avg', :].to_frame().T
            aux_df2 = pd.DataFrame(aux_real_overall_direct_smape_group).loc['avg', :].to_frame().T
            aux_df3 = pd.DataFrame(aux_real_overall_inner_class_smape_group).loc['avg', :].to_frame().T
            aux_df4 = pd.DataFrame(aux_real_overall_different_class_smape_group).loc['avg', :].to_frame().T
            aux_df1.insert(column = 'model_name', value = model_name, loc = 0)
            aux_df2.insert(column = 'model_name', value = model_name, loc = 0)
            aux_df3.insert(column = 'model_name', value = model_name, loc = 0)
            aux_df4.insert(column = 'model_name', value = model_name, loc = 0)
            aux_df1.insert(column = 'dataset', value = ds_name, loc = 0)
            aux_df2.insert(column = 'dataset', value = ds_name, loc = 0)
            aux_df3.insert(column = 'dataset', value = ds_name, loc = 0)
            aux_df4.insert(column = 'dataset', value = ds_name, loc = 0)        
            aux_df1.insert(column = 'typology', value = 'all_samples_class_group', loc = 0)
            aux_df2.insert(column = 'typology', value = 'direct_smape_group', loc = 0)
            aux_df3.insert(column = 'typology', value = 'inner_class_smape_group', loc = 0)
            aux_df4.insert(column = 'typology', value = 'different_class_smape_group', loc = 0)

            # Concatenate the results for the three different SMAPE calculations
            df1 = pd.concat([df1, aux_df1], axis = 0)
            df2 = pd.concat([df2, aux_df2], axis = 0)
            df3 = pd.concat([df3, aux_df3], axis = 0)
            df4 = pd.concat([df4, aux_df4], axis = 0)


        # Concatenate the results for the three different SMAPE calculations
        aux_real_final_df = pd.concat([df1, df2, df3, df4], axis = 0)
        real_final_df = pd.concat([real_final_df, aux_real_final_df], axis = 0)

        real_final_df.to_csv(os.path.join(target_results_path, 'smape_results_real.csv'), index = True)

        tqdm.tqdm.write(f"Finished SMAPE real analysis for dataset {ds_name}")