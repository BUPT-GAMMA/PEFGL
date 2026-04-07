import os
import pandas as pd
import torch.nn as nn
criterion_dict = {'Accuracy': nn.BCEWithLogitsLoss(), 'MAE': nn.MSELoss(),'ROC-AUC':nn.BCEWithLogitsLoss(),'Average Precision': nn.BCEWithLogitsLoss()}

def straight_through_threshold(x, threshold):
    if x is None:
        return None
    y_hard = (x > threshold).float()
    return y_hard + (x - x.detach())

def collect_and_save_centralized_data(client_list, generated_data_dir, args, seed):
    
    all_selected_molecules = []
    total_molecules = 0
    
    
    for client in client_list:
        if hasattr(client, 'selected_molecules') and client.selected_molecules:
            client_molecules = len(client.selected_molecules)
            all_selected_molecules.extend(client.selected_molecules)
            total_molecules += client_molecules
        else:
            print(f"客户端 {client.client_id}: 0 个分子")
    
    if all_selected_molecules:
        output_dir = os.path.join(generated_data_dir, f'alpha_{args.alpha}', f'seed_{seed}', 'cen')
        os.makedirs(output_dir, exist_ok=True)
        
        df_centralized = pd.DataFrame(all_selected_molecules)
        output_path = os.path.join(output_dir, 'centralized_selected_molecules.csv')
        df_centralized.to_csv(output_path, index=False)
        
        label_counts = df_centralized['target_label'].value_counts().to_dict()
        client_counts = df_centralized['client_id'].value_counts().to_dict()
        
        
        return output_path
    else:
        return None