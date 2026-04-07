from copy import deepcopy
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from models import SimpleMolecularMask
from utils import straight_through_threshold

class Server(object):
    def __init__(self, train_client, dataset, model, device, logger, args):
        self.dataset = dataset
        self.clients = train_client
        self.train_clients = train_client
        self.num_train_graphs = [len(client.trainset) for client in self.train_clients]
        self.coefficients = [num_train_graph / sum(self.num_train_graphs) for num_train_graph in self.num_train_graphs]
        self.metric = dataset['train'].metric
        self.model = deepcopy(model)
        stat_dict = {'Accuracy': self.get_acc, 'MAE': self.get_mae,'ROC-AUC':self.get_auc,'Average Precision':self.get_ap}
        self.get_stat = stat_dict[self.metric]
        self.logger = logger
        self.args = args
        self.best_model_state = None
        self.ood_test_dataset = dataset['test']
        from torch_geometric.loader import DataLoader
        self.ood_test_loader = DataLoader(self.ood_test_dataset, batch_size=args.batch_size, shuffle=False)
        self.grad_mean = {}
        sample_data = dataset['train'][0]
        input_dim = sample_data.x.size(1)
        self.global_mask = SimpleMolecularMask(
            input_dim=input_dim,
            hidden_dim=args.mask_hidden_dim,
            num_gcn_layers=args.mask_gcn_layers,
            dropout=args.mask_dropout,
            mlp_layers=args.mask_mlp_layers,

        ).to(device)
        self.device = device

    def compute_grad_mean(self, selected_clients):
        if not selected_clients:
            return
            
        grad_sum = {}
        num_clients = len(selected_clients)
        
        for client in selected_clients:
            if hasattr(client, 'current_grads') and client.current_grads:
                for name, grad in client.current_grads.items():
                    if name not in grad_sum:
                        grad_sum[name] = grad.clone()
                    else:
                        grad_sum[name] += grad

        self.grad_mean = {name: grad / num_clients for name, grad in grad_sum.items()}

    def train(self, rounds):
        best_test_res = 10000 if self.metric == 'MAE' else 0.
        best_round = 0  
        warmup_rounds = 5
        
        for r in range(1, rounds + 1):
            if r == warmup_rounds + 1:
                
                trainset_updated = False
                for client in self.train_clients:
                    if client.load_generated_data_if_needed():
                        trainset_updated = True

                if trainset_updated:
                    self.num_train_graphs = [len(client.trainset) for client in self.train_clients]
                    self.coefficients = [num_train_graph / sum(self.num_train_graphs) for num_train_graph in self.num_train_graphs]
            
            if  r == 1 :
                for client in self.train_clients:
                    client.compute_gradients()

                self.compute_grad_mean(self.train_clients)
                for client in self.train_clients:
                    client.grad_mean = self.grad_mean

            
            averaged_weights = {}
            averaged_mask_weights = {}  
            
            for i, client in enumerate(self.train_clients):
                client.set_parameters(self.model)
                if self.global_mask is not None:
                    client.set_mask_parameters(self.global_mask)
                
                client.current_round = r
                weight = client.local_update()
                
                for key in self.model.state_dict().keys():
                    if key in averaged_weights.keys():
                        averaged_weights[key] += self.coefficients[i] * deepcopy(weight)[key]
                    else:
                        averaged_weights[key] = self.coefficients[i] * deepcopy(weight)[key]
                
                if self.global_mask is not None :
                    mask_weight = client.mask_module.state_dict()
                    for key in mask_weight.keys():
                        if key in averaged_mask_weights.keys():
                            averaged_mask_weights[key] += self.coefficients[i] * deepcopy(mask_weight)[key]
                        else:
                            averaged_mask_weights[key] = self.coefficients[i] * deepcopy(mask_weight)[key]

            self.model.load_state_dict(averaged_weights)
            if self.global_mask is not None and averaged_mask_weights:
                self.global_mask.load_state_dict(averaged_mask_weights)
            
            if r >= 1:
                self.compute_grad_mean(self.train_clients)  
                for client in self.train_clients:
                    client.grad_mean = self.grad_mean  
            
            test_loss, test_res = self.get_stat(r)
            if self.metric == 'MAE':
                if test_res < best_test_res:
                    best_test_res = test_res
                    best_round = r
                    self.best_model_state = deepcopy(self.model.state_dict())
                    if self.global_mask is not None:
                        self.best_mask_state = deepcopy(self.global_mask.state_dict())
            else:
                if test_res > best_test_res:
                    best_test_res = test_res
                    best_round = r
                    self.best_model_state = deepcopy(self.model.state_dict())
                    if self.global_mask is not None:
                        self.best_mask_state = deepcopy(self.global_mask.state_dict())

        self.model.load_state_dict(self.best_model_state)
        if self.global_mask is not None and hasattr(self, 'best_mask_state'):
            self.global_mask.load_state_dict(self.best_mask_state)
            
        ood_test_loss, ood_test_res = self.evaluate_ood_test()
        self.logger.info(f'Best round {best_round}, OOD Test Results - Loss: {ood_test_loss:.5f}, {self.metric}: {ood_test_res:.5f}')
        return best_test_res, best_round, ood_test_res
    
    def evaluate_ood_test(self):
        self.model.eval()
        return self.evaluate_auc_single(self.ood_test_loader)

    def evaluate_acc_single(self, loader):
        self.model.eval()
        if self.global_mask is not None:
            self.global_mask.eval()
            
        pred_list = []
        label_list = []
        total_loss = 0
        total_acc = 0
        total_samples = 0
        with torch.no_grad():
            for data in loader:
                data = data.to(next(self.model.parameters()).device)
                
                if self.global_mask is not None:
                    edge_mask_raw, node_mask_raw = self.global_mask(data)
                    edge_mask = straight_through_threshold(edge_mask_raw, self.args.edge_threshold)
                    node_mask = straight_through_threshold(node_mask_raw, self.args.node_threshold)
                    out = self.model(data, edge_mask, node_mask)
                else:
                    out = self.model(data, None, None)
                    
                criterion = torch.nn.CrossEntropyLoss()
                loss = criterion(out, data.y.view(out.shape).float())
                total_loss += loss.item() * data.num_graphs
                probs = torch.sigmoid(out)
                predictions = (probs > 0.5).float()
                correct = (predictions == data.y.view(out.shape)).float()
                accuracy = correct.mean().item()
                
                total_acc += accuracy * data.num_graphs
                total_samples += data.num_graphs
        avg_loss = total_loss / len(loader.dataset)
        acc = total_acc / total_samples

        return avg_loss, acc

    def evaluate_auc_single(self, loader):
        self.model.eval()
        if self.global_mask is not None:
            self.global_mask.eval()
            
        y_true = []
        y_scores = []
        total_loss = 0
        total_samples = 0

        with torch.no_grad():
            for data in loader:
                data = data.to(next(self.model.parameters()).device)  
                
                if self.global_mask is not None:
                    edge_mask_raw, node_mask_raw = self.global_mask(data)
                    edge_mask = straight_through_threshold(edge_mask_raw, self.args.edge_threshold)
                    node_mask = straight_through_threshold(node_mask_raw, self.args.node_threshold)
                    pred = self.model(data, edge_mask, node_mask)
                else:
                    pred = self.model(data, None, None)
                    
                y = data.y.view(pred.shape).float()

                criterion = torch.nn.BCEWithLogitsLoss()  
                loss = criterion(pred, y)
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

        return avg_loss, avg_roc    
    def get_acc(self, r):
        train_loss_list = []
        train_acc_list = []
        test_loss_list = []
        test_acc_list = []
        train_sizes = []  
        test_sizes = []   
        
        for i, client in enumerate(self.train_clients):
            client.set_parameters(self.model)
            if self.global_mask is not None:
                client.set_mask_parameters(self.global_mask)
            train_results, test_results = client.stats()

            loss, acc, length = train_results
            train_loss_list.append(loss)
            train_acc_list.append(acc)
            train_sizes.append(length)

            loss, acc, length = test_results
            test_loss_list.append(loss)
            test_acc_list.append(acc)
            test_sizes.append(length)
        
        train_weights = [size/sum(train_sizes) for size in train_sizes]
        test_weights = [size/sum(test_sizes) for size in test_sizes]
        train_loss = sum(l * w for l, w in zip(train_loss_list, train_weights))
        train_acc = sum(a * w for a, w in zip(train_acc_list, train_weights))
        test_loss = sum(l * w for l, w in zip(test_loss_list, test_weights))
        test_acc = sum(a * w for a, w in zip(test_acc_list, test_weights))

        log_info = ''.join(['| Round:{:4d} '.format(r),
                            '| train_loss: {:7.5f} '.format(train_loss),
                            '| test_loss: {:7.5f} '.format(test_loss),
                            '| train_acc: {:7.5f} '.format(train_acc),
                            '| test_acc: {:7.5f} |'.format(test_acc)])
        self.logger.info(log_info)
        return test_loss, test_acc

    def get_mae(self, r):
        train_loss_list = []
        train_mae_list = []
        test_loss_list = []
        test_mae_list = []

        for i, client in enumerate(self.train_clients):
            client.set_parameters(self.model)
            if self.global_mask is not None:
                client.set_mask_parameters(self.global_mask)
            train_results, test_results = client.stats()

            loss, mae = train_results
            train_loss_list.append(loss)
            train_mae_list.append(mae)

            loss, mae = test_results
            test_loss_list.append(loss)
            test_mae_list.append(mae)

        train_loss = sum(train_loss_list) / len(train_loss_list)
        train_mae = sum(train_mae_list) / len(train_mae_list)
        test_loss = sum(test_loss_list) / len(test_loss_list)
        test_mae = sum(test_mae_list) / len(test_mae_list)

        log_info = ''.join(['| Round:{:4d} '.format(r),
                            '| train_loss: {:7.5f} '.format(train_loss),
                            '| test_loss: {:7.5f} '.format(test_loss),
                            '| train_mae: {:7.5f} '.format(train_mae),
                            '| test_mae: {:7.5f} |'.format(test_mae)])
        self.logger.info(log_info)
        return test_loss, test_mae
    
    def get_auc(self, r):
        train_loss_list = []
        train_auc_list = []
        test_loss_list = []
        test_auc_list = []
        train_sizes = []  
        test_sizes = []   
        
        for i, client in enumerate(self.train_clients):
            client.set_parameters(self.model)
            if self.global_mask is not None:
                client.set_mask_parameters(self.global_mask)
            train_results, test_results = client.stats()

            loss, auc, length = train_results
            train_loss_list.append(loss)
            train_auc_list.append(auc)
            train_sizes.append(length)

            loss, auc, length = test_results
            if length > 0:
                test_loss_list.append(loss)
                test_auc_list.append(auc)
                test_sizes.append(length)

        train_weights = [size/sum(train_sizes) for size in train_sizes]
        test_weights = [size/sum(test_sizes) for size in test_sizes]
        
        train_loss = sum(l * w for l, w in zip(train_loss_list, train_weights))
        train_auc = sum(a * w for a, w in zip(train_auc_list, train_weights))
        test_loss = sum(l * w for l, w in zip(test_loss_list, test_weights))
        test_auc = sum(a * w for a, w in zip(test_auc_list, test_weights))

        log_info = ''.join(['| Round:{:4d} '.format(r),
                            '| train_loss: {:7.5f} '.format(train_loss),
                            '| test_loss: {:7.5f} '.format(test_loss),
                            '| train_auc: {:7.5f} '.format(train_auc),
                            '| test_auc: {:7.5f} |'.format(test_auc)])
        self.logger.info(log_info)
        return test_loss, test_auc
    
    def get_ap(self, r):
        train_loss_list = []
        train_ap_list = []
        test_loss_list = []
        test_ap_list = []
        
        for i, client in enumerate(self.train_clients):
            client.set_parameters(self.model)
            if self.global_mask is not None:
                client.set_mask_parameters(self.global_mask)
            train_results, test_results = client.stats()

            loss, ap = train_results
            train_loss_list.append(loss)
            train_ap_list.append(ap)
    
            loss, ap = test_results
            test_loss_list.append(loss)
            test_ap_list.append(ap)
        
        train_loss = sum(train_loss_list) / len(train_loss_list)
        train_acc = sum(train_ap_list) / len(train_ap_list)
        test_loss = sum(test_loss_list) / len(test_loss_list)
        test_acc = sum(test_ap_list) / len(test_ap_list)

        log_info = ''.join(['| Round:{:4d} '.format(r),
                            '| train_loss: {:7.5f} '.format(train_loss),
                            '| test_loss: {:7.5f} '.format(test_loss),
                            '| train_acc: {:7.5f} '.format(train_acc),
                            '| test_acc: {:7.5f} |'.format(test_acc)])
        self.logger.info(log_info)
        return test_loss, test_acc
