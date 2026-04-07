import os
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score
from rdkit import Chem
from models import FedGNN, SimpleMolecularMask
from utils import criterion_dict, straight_through_threshold
class MergedDataset:
    def __init__(self, merged_data, original_dataset):
        self.data = merged_data
        self.metric = original_dataset.metric
        self.num_classes = original_dataset.num_classes
        
        if hasattr(original_dataset, 'mol_name'):
            self.mol_name = original_dataset.mol_name
        if hasattr(original_dataset, 'dataset_type'):
            self.dataset_type = original_dataset.dataset_type
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]
    
    def __iter__(self):
        return iter(self.data)


class Client(object):
    def __init__(self, client_id, client_train_partitions, client_test_partitions, args, device, generated_data_dir=None, seed=None):
        self.client_id = client_id
        self.args = args  
        self.device = device
        self.dataset = client_train_partitions
        self.trainset = client_train_partitions
        self.model = FedGNN(client_train_partitions, args.hidden, num_layer=args.num_layer).to(device)

        self.generated_data_dir = generated_data_dir
        self.seed = seed
        self.original_trainset = client_train_partitions
        self.trainset = client_train_partitions  
        self.generated_data_loaded = False  
        self.testset = client_test_partitions
        test_labels = []
        for data in self.testset:
            if hasattr(data, 'y'):
                y = data.y.view(-1).cpu().numpy()
                test_labels.extend(y)
        
        test_labels = np.array(test_labels)
        num_label_0 = np.sum(test_labels == 0)
        num_label_1 = np.sum(test_labels == 1)
        total_samples = len(test_labels)
        
        print(f"Client {self.client_id} Test Set Label Distribution:")
        print(f"  Label 0: {num_label_0} samples ({num_label_0/total_samples*100:.2f}%)")
        print(f"  Label 1: {num_label_1} samples ({num_label_1/total_samples*100:.2f}%)")
        self.train_loader = DataLoader(self.trainset, batch_size=args.batch_size, shuffle=True,exclude_keys=['fold', 'id', 'idx', 'smiles', 'scaffold', 'domain_id', 'env_id'])
        self.test_loader = DataLoader(self.testset, batch_size=args.batch_size, shuffle=False,exclude_keys=['fold', 'id', 'idx', 'smiles', 'scaffold', 'domain_id', 'env_id'])
        if args.dataset_name == 'sider':
            self.num_tasks = 27
        elif args.dataset_name == 'clintox':
            self.num_tasks = 2
        elif args.dataset_name == 'TOX21':
            self.num_tasks = 12
        else:
            self.num_tasks = 1

        self.lr = args.lr
        self.epochs = args.epochs
        self.metric = client_train_partitions.metric
        self.num_classes = client_train_partitions.num_classes
        self.criterion = criterion_dict[self.metric]
        stat_dict = {'Accuracy': self.evaluate_acc, 'MAE': self.evaluate_mae,'ROC-AUC':self.evaluate_auc,'Average Precision':self.evaluate_ap}
        self.get_stat = stat_dict[self.metric]
        self.mask_module = SimpleMolecularMask(
            input_dim=client_train_partitions[0].x.size(1),  # 特征维度
            hidden_dim=args.mask_hidden_dim,
            num_gcn_layers=args.mask_gcn_layers,
            dropout=args.mask_dropout,
            mlp_layers=args.mask_mlp_layers,
        ).to(device)
        self.current_grads = {}
        self.grad_mean = {}
        self.penalty_weight = args.penalty_weight
        all_param_groups = []
        all_param_groups.append({"params": self.model.gnn.parameters(), "lr": args.lr})
        all_param_groups.append({"params": self.model.graph_pred_linear.parameters(), "lr": args.lr * args.lr_scale})
        all_param_groups.append({
            "params": self.mask_module.parameters(), 
            "lr": args.mask_lr
        })


        self.optimizer = torch.optim.Adam(all_param_groups, weight_decay=args.decay)
        warmup_rounds = 5
        target_lr = 0.01  

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = target_lr  

        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer,
            start_factor=0.1,   
            end_factor=1.0,     
            total_iters=warmup_rounds
        )

        
        total_rounds = args.rounds 
        decay_rounds = total_rounds - warmup_rounds 
        decay_times = decay_rounds // 10  
        gamma = math.pow(0.1, 1/decay_times)  

        decay_scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=10,  
            gamma=gamma
        )

        # 组合调度器
        self.scheduler = torch.optim.lr_scheduler.SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, decay_scheduler],
            milestones=[warmup_rounds]
        )

        self.warmup_rounds = warmup_rounds

    def compute_gradients(self):
        self.model.train()
        self.mask_module.train()
        self.current_grads = {}
        

        self.optimizer.zero_grad()
        

        for iteration, data in enumerate(self.train_loader):
            data = data.to(self.device)

            edge_mask_raw, node_mask_raw = self.mask_module(data)
            edge_mask = straight_through_threshold(edge_mask_raw, self.args.edge_threshold)
            node_mask = straight_through_threshold(node_mask_raw, self.args.node_threshold)
            out = self.model(data, edge_mask, node_mask)
            

            y = data.y.view(out.shape).float()
            loss = self.criterion(out, y)
            loss.backward()

        for name, param in self.mask_module.named_parameters():
            if param.grad is not None:
                self.current_grads[name] = param.grad.clone().detach()
        
    def load_generated_data_if_needed(self):

        if (not self.generated_data_loaded and 
            self.generated_data_dir is not None):
            
            merged_trainset = self._load_and_merge_generated_data(
                self.original_trainset, self.generated_data_dir, self.args, self.seed
            )
            
            self.trainset = merged_trainset
            from torch_geometric.loader import DataLoader
            self.train_loader = DataLoader(
                self.trainset, 
                batch_size=self.args.batch_size, 
                shuffle=True,
                exclude_keys=['fold', 'id', 'idx', 'smiles', 'scaffold', 'domain_id', 'env_id']
            )
            
            self.generated_data_loaded = True

            
            return True  
        return False  


    def set_parameters(self, model):
        for (_, new_param), (name, old_param) in zip(model.named_parameters(), self.model.named_parameters()):
            old_param.data = new_param.data.clone()

    def set_mask_parameters(self, global_mask):
        if self.mask_module is not None and global_mask is not None:
            for (_, new_param), (_, old_param) in zip(global_mask.named_parameters(), self.mask_module.named_parameters()):
                old_param.data = new_param.data.clone()

    def _load_and_merge_generated_data(self, original_trainset, generated_data_dir, args, seed):
        
        client_dir = os.path.join(generated_data_dir, f'alpha_{args.alpha}', f'seed_{seed}', f'client_{self.client_id}')
        generated_data = []
        selected_molecules = []  
        
        if os.path.exists(client_dir):
            
            for file in os.listdir(client_dir):
                if file.endswith('.csv') and file.startswith('molecules_label_'):
                    csv_path = os.path.join(client_dir, file)
                    try:
                        df = pd.read_csv(csv_path)
                        for _, row in df.iterrows():
                            smiles = row['smiles']
                            label = int(row['target_label'])

                            data = self._smiles_to_pyg_data(smiles, label)
                            if data is not None:
                                generated_data.append(data)
                                selected_molecules.append({
                                    'smiles': smiles,
                                    'target_label': label,
                                    'client_id': self.client_id,
                                    'source_file': file
                                })
                                
                    except Exception as e:
                        print(f"警告: 加载文件 {csv_path} 失败: {e}")
            
            print(f"客户端 {self.client_id}: 初始加载 {len(generated_data)} 个生成的分子")
        
        if generated_data:
            filtered_data, filter_stats = self._combined_filtering_strategy(generated_data)
            if len(filtered_data) < len(selected_molecules):
                filtered_indices = filter_stats.get('selected_indices', list(range(len(filtered_data))))
                selected_molecules = [selected_molecules[i] for i in filtered_indices if i < len(selected_molecules)]
            
            self.selected_molecules = selected_molecules
            
            if filtered_data:
                original_data_cpu = []
                for data in original_trainset:
                    data_cpu = data.clone() if hasattr(data, 'clone') else data
                    data_cpu.x = data_cpu.x.cpu() if hasattr(data_cpu, 'x') and data_cpu.x is not None else None
                    data_cpu.edge_index = data_cpu.edge_index.cpu() if hasattr(data_cpu, 'edge_index') and data_cpu.edge_index is not None else None
                    data_cpu.edge_attr = data_cpu.edge_attr.cpu() if hasattr(data_cpu, 'edge_attr') and data_cpu.edge_attr is not None else None
                    data_cpu.y = data_cpu.y.cpu() if hasattr(data_cpu, 'y') and data_cpu.y is not None else None
                    original_data_cpu.append(data_cpu)
                filtered_data_cpu = []
                for data in filtered_data:
                    data.x = data.x.cpu() if hasattr(data, 'x') and data.x is not None else None
                    data.edge_index = data.edge_index.cpu() if hasattr(data, 'edge_index') and data.edge_index is not None else None
                    data.edge_attr = data.edge_attr.cpu() if hasattr(data, 'edge_attr') and data.edge_attr is not None else None
                    data.y = data.y.cpu() if hasattr(data, 'y') and data.y is not None else None
                    filtered_data_cpu.append(data)
                
                merged_data = original_data_cpu + filtered_data_cpu
                merged_trainset = MergedDataset(merged_data, original_trainset)
                
                # print(f"客户端 {self.client_id}: 筛选后训练集大小从 {len(original_trainset)} 增加到 {len(merged_trainset)}")
                # print(f"  (筛选前: {len(generated_data)}, 筛选后: {len(filtered_data)})")
                return merged_trainset
            else:
                print(f"客户端 {self.client_id}: 筛选后无有效数据，使用原始训练集")
                return original_trainset
        else:
            print(f"客户端 {self.client_id}: 未找到生成数据，使用原始训练集")
            return original_trainset
    
    def _smiles_to_pyg_data(self, smiles, label):
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
                
            from loader import mol_to_graph_data_obj_simple
            data = mol_to_graph_data_obj_simple(mol)
            
            data.y = torch.tensor([label], dtype=torch.long)
            
            data.x = data.x.cpu() if data.x is not None else None
            data.edge_index = data.edge_index.cpu() if data.edge_index is not None else None
            data.edge_attr = data.edge_attr.cpu() if data.edge_attr is not None else None
            data.y = data.y.cpu()
            
            return data
        except Exception as e:
            print(f"警告: 处理SMILES {smiles} 失败: {e}")
            return None
    
    def _extract_features(self, data_list):
        if len(data_list) == 0:
            return np.empty((0, self.args.hidden))
        
        self.model.eval()
        features = []
        
        with torch.no_grad():
            for data in data_list:
                try:
                    data = data.to(self.device)
                    # 使用现有的get_embeddings方法
                    graph_embedding = self.model.get_embeddings(data)
                    features.append(graph_embedding.cpu().numpy().flatten())
                except Exception as e:
                    print(f"Warning: 特征提取失败: {e}")
                    continue
        
        return np.array(features) if features else np.empty((0, self.args.hidden))

    def _feature_space_knn_filtering(self, generated_data, percentile=70):
        
        if len(generated_data) == 0:
            return []
        
        original_features = self._extract_features(self.trainset)
        generated_features = self._extract_features(generated_data)
        
        if len(original_features) == 0 or len(generated_features) == 0:
            print("特征提取失败，跳过特征空间筛选")
            return generated_data
        

        k = min(5, len(original_features), max(1, len(original_features) // 3))
        
        # K近邻距离计算
        from sklearn.neighbors import NearestNeighbors
        nbrs = NearestNeighbors(n_neighbors=k, metric='euclidean').fit(original_features)
        distances, _ = nbrs.kneighbors(generated_features)
        avg_distances = distances.mean(axis=1)
        
        
        threshold = np.percentile(avg_distances, percentile)
        selected_mask = avg_distances <= threshold
        selected_indices = np.where(selected_mask)[0]
        
        print(f"  K近邻筛选: K={k}, 阈值={percentile}%, 距离阈值={threshold:.4f}")
        
        return [generated_data[i] for i in selected_indices]

    def _is_reasonable_sample(self, decision_margin):
        min_val = self.args.reasonable_logit_min
        max_val = self.args.reasonable_logit_max
        return min_val <= decision_margin <= max_val

    def _hybrid_filtering_strategy(self, generated_data):
        
        if len(generated_data) == 0:
            return [], {}
        
        self.model.eval()
        correct_samples = []
        incorrect_but_reasonable = []
        
        with torch.no_grad():
            for i, data in enumerate(generated_data):
                try:
                    data = data.to(self.device)

                    output = self.model(data)
                    
                    logit_value = output.cpu().item()
                    prob_1 = torch.sigmoid(output).item()
                    predicted = 1 if prob_1 > 0.5 else 0
                    true_label = data.y.cpu().item()
                    decision_margin = abs(logit_value)
                    
                    sample_info = {
                        'index': i,
                        'predicted': predicted,
                        'true_label': true_label,
                        'decision_margin': decision_margin,
                        'confidence': max(prob_1, 1 - prob_1),
                        'logit': logit_value
                    }
                    
                    if predicted == true_label:
                        correct_samples.append(sample_info)
                    else:
                        if self._is_reasonable_sample(decision_margin):
                            incorrect_but_reasonable.append(sample_info)
                            
                except Exception as e:
                    print(f"Warning: 分析失败: {e}")
                    continue
        

        selected_samples = []

        max_samples = min(15, int(len(self.trainset) * 0.2))
        print(f"候选样本: {len(correct_samples)} 正确, {len(incorrect_but_reasonable)} 错误但合理")
        
        if len(correct_samples) > 0:
            if len(correct_samples) <= max_samples:
                selected_samples.extend(correct_samples)
                remaining_quota = max_samples - len(correct_samples)
                
            else:

                correct_samples.sort(key=lambda x: x['decision_margin'])
                start_ratio = self.args.correct_start_ratio
                mid_start = int(len(correct_samples) * start_ratio)
                mid_end = min(mid_start + max_samples, len(correct_samples))
                selected_samples.extend(correct_samples[mid_start:mid_end])
                remaining_quota = 0
                
        else:
            remaining_quota = max_samples
        
        if len(incorrect_but_reasonable) > 0:
            incorrect_but_reasonable.sort(key=lambda x: x['decision_margin'])
            if remaining_quota > 0:
                    supplement_count = min(remaining_quota, len(incorrect_but_reasonable) // 2)  
            else:
                supplement_count = min(1, len(incorrect_but_reasonable))
            if supplement_count > 0:
                mid_ratio = self.args.incorrect_mid_ratio
                mid_point = int(len(incorrect_but_reasonable) * mid_ratio)
                start_idx = max(0, mid_point - supplement_count // 2)
                supplement_samples = incorrect_but_reasonable[start_idx:start_idx + supplement_count]
                selected_samples.extend(supplement_samples)
                
        

        final_indices = [sample['index'] for sample in selected_samples]
        filtered_data = [generated_data[i] for i in final_indices]
        
        correct_count = sum(1 for s in selected_samples if s['predicted'] == s['true_label'])
        
        filter_stats = {
            'total_samples': len(generated_data),
            'correct_candidates': len(correct_samples),
            'incorrect_but_reasonable': len(incorrect_but_reasonable),
            'selected_samples': len(filtered_data),
            'selected_correct': correct_count,
            'accuracy_ratio': correct_count / len(filtered_data) if filtered_data else 0
        }
        
        return filtered_data, filter_stats


    def _combined_filtering_strategy(self, generated_data):
        
        if len(generated_data) == 0:
            return [], {}
        
        
        stage1_filtered = self._feature_space_knn_filtering(generated_data, percentile=70.0)
        
        if len(stage1_filtered) == 0:
            stage1_filtered = self._feature_space_knn_filtering(generated_data, percentile=85)
        
        if len(stage1_filtered) > 0:
            stage2_filtered, filter_stats = self._hybrid_filtering_strategy(stage1_filtered)
            
            filter_stats['feature_space_filtered'] = len(generated_data) - len(stage1_filtered)
            filter_stats['total_selection_ratio'] = len(stage2_filtered) / len(generated_data) if len(generated_data) > 0 else 0
            
            
            return stage2_filtered, filter_stats
        else:
            return [], {
                'total_samples': len(generated_data),
                'selected_samples': 0,
                'feature_space_filtered': len(generated_data),
                'total_selection_ratio': 0.0
            }



    def local_update(self):
        optimizer = self.optimizer
        self.model.train() 
        self.mask_module.train()
        accumulated_grads = {}
        total_batches = 0
        for epoch in range(1, self.epochs + 1):
            for iteration, data in enumerate(self.train_loader):
                data = data.to(self.device)
                if data.num_graphs == 1:
                    for module in self.model.modules():
                        if isinstance(module, torch.nn.BatchNorm1d):
                            module.eval()
                edge_mask_raw, node_mask_raw = self.mask_module(data)
                edge_mask = straight_through_threshold(edge_mask_raw, self.args.edge_threshold)
                node_mask = straight_through_threshold(node_mask_raw, self.args.node_threshold)
                out = self.model(data, edge_mask, node_mask)                           
                if self.metric == 'Accuracy':
                    loss = self.criterion(out, data.y.view(out.shape).float())
                elif self.metric == 'ROC-AUC':
                    y = data.y.view(out.shape).float()  
                    loss = self.criterion(out, y)
                elif self.metric == 'MAE':
                    loss = self.criterion(out, data.y)
                else:
                    y = data.y.view(out.shape).float()
                    valid_mask = ~torch.isnan(y)
                    if valid_mask.any():
                        loss = self.criterion(out[valid_mask], y[valid_mask])

                penalty_value = torch.tensor(0.0, device=self.device)
                if self.grad_mean :
                    for mask_name, mask_param in self.mask_module.named_parameters():
                        if mask_name in self.grad_mean:  
                            grad = torch.autograd.grad(loss, mask_param, create_graph=True, retain_graph=True)[0]
                            diff = (grad - self.grad_mean[mask_name]).pow(2).sum()
                            penalty_value += diff
                
                loss += self.penalty_weight * penalty_value
                optimizer.zero_grad()
                loss.backward()
                for name, param in self.mask_module.named_parameters():
                    if param.grad is not None:
                        if name not in accumulated_grads:
                            accumulated_grads[name] = param.grad.clone().detach()
                        else:
                            accumulated_grads[name] += param.grad.clone().detach()
                optimizer.step()

        if accumulated_grads:
            self.current_grads = accumulated_grads 
        if hasattr(self, 'current_round') and hasattr(self, 'warmup_rounds'):
            if self.current_round <= self.warmup_rounds:
                self.scheduler.step()
            else:
                rounds_after_warmup = self.current_round - self.warmup_rounds
                if rounds_after_warmup % 10 == 0:
                    self.scheduler.step()

        return self.model.state_dict()

    def stats(self):
        train_results = self.get_stat(self.train_loader)
        test_results = self.get_stat(self.test_loader)

        return train_results, test_results

    def evaluate_acc(self, loader):
        self.model.eval()
        self.mask_module.eval()
            
        pred_list = []
        label_list = []
        total_loss = 0
        total_acc = 0
        total_samples = 0
        with torch.no_grad():
            for data in loader:
                data = data.to(self.device)
                
                edge_mask_raw, node_mask_raw = self.mask_module(data)
                edge_mask = straight_through_threshold(edge_mask_raw, self.args.edge_threshold)
                node_mask = straight_through_threshold(node_mask_raw, self.args.node_threshold)
                out = self.model(data, edge_mask, node_mask)
                    
                loss = self.criterion(out, data.y.view(out.shape).float())
                total_loss += loss.item() * data.num_graphs
                probs = torch.sigmoid(out)
                predictions = (probs > 0.5).float()
                correct = (predictions == data.y.view(out.shape)).float()
                accuracy = correct.mean().item()
                
                total_acc += accuracy * data.num_graphs
                total_samples += data.num_graphs
        avg_loss = total_loss / len(loader.dataset)
        acc = total_acc / total_samples
        return avg_loss, acc, len(loader.dataset)

    def evaluate_mae(self, loader):
        self.model.eval()
        self.mask_module.eval()
            
        errors = 0
        total_loss = 0
        with torch.no_grad():
            for data in loader:
                data = data.to(self.device)
                
                edge_mask_raw, node_mask_raw = self.mask_module(data)
                edge_mask = straight_through_threshold(edge_mask_raw, self.args.edge_threshold)
                node_mask = straight_through_threshold(node_mask_raw, self.args.node_threshold)
                out = self.model(data, edge_mask, node_mask)
                    
                loss = self.criterion(out, data.y)
                total_loss += loss.item() * data.num_graphs
                error = F.l1_loss(out, data.y)
                errors += error.item() * data.num_graphs
        avg_loss = total_loss / len(loader.dataset)
        mae = errors / len(loader.dataset)

        return avg_loss, mae
    
    def evaluate_auc(self, loader):
        self.model.eval()
        self.mask_module.eval()
            
        y_true = []
        y_scores = []
        total_loss = 0
        total_samples = 0

        with torch.no_grad():
            for data in loader:
                data = data.to(self.device)
                edge_mask_raw, node_mask_raw = self.mask_module(data)
                edge_mask = straight_through_threshold(edge_mask_raw, self.args.edge_threshold)
                node_mask = straight_through_threshold(node_mask_raw, self.args.node_threshold)
                pred = self.model(data, edge_mask, node_mask)
                    
                y = data.y.view(pred.shape).float()  

                loss = self.criterion(pred, y)
                total_loss += loss.item() * data.num_graphs
                total_samples += data.num_graphs
                
                y_true.append(y)
                y_scores.append(pred)

        y_true = torch.cat(y_true, dim=0).cpu().numpy()
        y_scores = torch.cat(y_scores, dim=0).cpu().numpy()

        roc_list = []
        for i in range(y_true.shape[1]):
            if np.sum(y_true[:,i] == 1) > 0 and np.sum(y_true[:,i] == 0) > 0:
                is_valid = ~np.isnan(y_true[:,i])  
                if np.sum(is_valid) > 0:
                    roc_list.append(roc_auc_score(y_true[is_valid,i], y_scores[is_valid,i]))

        avg_loss = total_loss / total_samples
        avg_roc = sum(roc_list)/len(roc_list) if roc_list else 0

        return avg_loss, avg_roc, total_samples
    
    def evaluate_ap(self, loader):
        self.model.eval()
        self.mask_module.eval()
            
        total_loss = 0
        total_samples = 0
        pred_all = []
        target_all = []

        with torch.no_grad():
            for data in loader:
                data = data.to(self.device)
                
                edge_mask_raw, node_mask_raw = self.mask_module(data)
                edge_mask = straight_through_threshold(edge_mask_raw, self.args.edge_threshold)
                node_mask = straight_through_threshold(node_mask_raw, self.args.node_threshold)
                out = self.model(data, edge_mask, node_mask)
                    
                y = data.y.view(out.shape).float()  
                
                valid_mask = ~torch.isnan(y)
                if valid_mask.any():
                    loss = self.criterion(
                        out[valid_mask],
                        y[valid_mask]
                    )
                    total_loss += loss.item() * data.num_graphs
                    total_samples += data.num_graphs

                pred_all.append(torch.sigmoid(out).cpu().numpy())
                target_all.append(y.cpu().numpy())

        pred_all = np.concatenate(pred_all, axis=0)    
        target_all = np.concatenate(target_all, axis=0) 
        
        task_aps = []
        num_tasks = pred_all.shape[1]
        valid_tasks = 0

        for task_idx in range(num_tasks):
            task_pred = pred_all[:, task_idx]
            task_target = target_all[:, task_idx]
            
            valid_mask = ~np.isnan(task_target)
            task_pred = task_pred[valid_mask]
            task_target = task_target[valid_mask]
            
            if len(task_target) > 0 and np.sum(task_target == 1) > 0 and np.sum(task_target == 0) > 0:
                try:
                    ap = average_precision_score(task_target, task_pred)
                    task_aps.append(ap)
                    valid_tasks += 1
                except Exception as e:
                    print(f"Task {task_idx} AP calculation failed: {e}")
                    continue


        avg_loss = total_loss / total_samples if total_samples > 0 else float('inf')
        mean_ap = np.nanmean(task_aps) if task_aps else 0
        
        
        return avg_loss, mean_ap

