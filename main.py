import os
import argparse
import logging
import numpy as np
import random
import torch

from logger import Mylogger
from data import load_data_dr_size, load_data_dr_hiv_size, load_data_dr_bbbp_seen, load_data_dr_hiv_leave_seen
from client import Client
from server import Server
from models import FedGNN
from utils import collect_and_save_centralized_data

def run(args, seed):
    arch_name = os.path.basename(__file__).split('.')[0]
    formatter = logging.Formatter('%(asctime)s - %(message)s')
    filename = f'log/{args.dataset_name}_{arch_name}_{args.num_local_graphs}_{args.lr}_{args.epochs}_{args.domain}.log'
    logger = Mylogger(filename, formatter)

    print(' | Dataset:           ', args.dataset_name,
          '\n | Domain:            ', args.domain,
          '\n | num_local_graphs:  ', args.num_local_graphs,
          '\n | lr:                ', args.lr,
          '\n | lr_scale:          ', args.lr_scale,
          '\n | epochs:            ', args.epochs,
          '\n | hidden:            ', args.hidden,
          '\n | batch_size:        ', args.batch_size,
          '\n | gpu_id:            ', args.gpu_id,
          '\n | seed:              ', seed)

    device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)  
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'  
    
    generated_data_dir = args.generated_data_dir


    if args.heterogeneity == 'label':
        if args.dataset_name.lower() == 'hiv':
            dataset, client_train_partitions, client_test_partitions = load_data_dr_hiv_leave_seen(
                dataset_name=args.dataset_name, 
                data_path=args.data_path, 
                domain=args.domain,
                use_dirichlet=True,
                alpha=args.alpha,
                num_clients=args.num_clients,
                logger=logger)
        else:
            dataset, client_train_partitions, client_test_partitions = load_data_dr_bbbp_seen(
                dataset_name=args.dataset_name, 
                data_path=args.data_path, 
                domain=args.domain,
                use_dirichlet=True,
                alpha=args.alpha,
                num_clients=args.num_clients,
                logger=logger)
    elif args.heterogeneity == 'size':
        if args.dataset_name.lower() == 'hiv':
            dataset, client_train_partitions, client_test_partitions = load_data_dr_hiv_size(
                dataset_name=args.dataset_name, 
                data_path=args.data_path, 
                domain=args.domain,
                use_dirichlet=True,
                alpha=args.alpha,
                num_clients=args.num_clients,
                logger=logger)
        else:
            dataset, client_train_partitions, client_test_partitions = load_data_dr_size(
                dataset_name=args.dataset_name, 
                data_path=args.data_path, 
                domain=args.domain,
                use_dirichlet=True,
                alpha=args.alpha,
                num_clients=args.num_clients,
                logger=logger)
    else:
        raise ValueError(f"Unsupported heterogeneity type: {args.heterogeneity}")

    model = FedGNN(dataset['train'], args.hidden, num_layer=args.num_layer).to(device)
    
    if not args.input_model_file == "":
        logger.info(f"正在从 {args.input_model_file} 加载预训练模型...")
        model.load_pretrained(args.input_model_file + ".pth",args.gpu_id)
        logger.info("预训练模型加载完成")


    num_clients = len(client_train_partitions)
    client_ids = [i for i in range(num_clients)]
    client_list = [
        Client(
            client_id, 
            client_train_partitions[client_id], 
            client_test_partitions[client_id], 
            args, 
            device,
            generated_data_dir=generated_data_dir,
            seed=seed  
        ) 
        for client_id in client_ids
    ]
    server = Server(client_list, dataset, model, device, logger, args)
    best_test_res, best_round, test_client_res = server.train(rounds=args.rounds)
    log_info = ''.join(['| Arch: {:s} '.format(arch_name),
                        '| dataset: {:s} '.format(args.dataset_name),
                        '| lr: {:6.4f} '.format(args.lr),
                        '| lr_scale: {:6.4f} '.format(args.lr_scale),
                        '| alpha: {:6.4f} '.format(args.alpha),
                        '| mask_hidden_dim: {:2d} '.format(args.mask_hidden_dim),
                        '| mask_lr: {:6.4f} '.format(args.mask_lr),
                        '| seed: {:2d} '.format(seed),
                        '| best_test_res: {:7.5f} |'.format(best_test_res),                        
                        '| best_round: {:4d} |'.format(best_round)])
    logger.info(log_info)

    return best_test_res, best_round, test_client_res

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_name', type=str, default='bace', help='dataset used for training')
    parser.add_argument('--domain', type=str, default='scaffold', help='data partition setting')
    parser.add_argument('--data_path', type=str, default='', help='data directory')
    parser.add_argument('--alpha', type=float, default=0.1, help='concentration parameter for Dirichlet distribution (default: 0.5)')
    parser.add_argument('--num_clients', type=int, default=10, help='number of clients for Dirichlet partitioning (default: 4)')
    parser.add_argument('--num_local_graphs', type=int, default=1000, help='number of local graphs (default: 1000)')
    parser.add_argument('--epochs', type=int, default=1, help='number of local epochs (default: 1)')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size for training (default: 32)')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate (default: 0.001)')
    parser.add_argument('--lr_scale', type=float, default=1,help='relative learning rate for the feature extraction layer (default: 1)')
    parser.add_argument('--decay', type=float, default=0,help='weight decay (default: 0)')
    parser.add_argument('--rounds', type=int, default=100, help='number of rounds (default: 100)')
    parser.add_argument('--hidden', type=int, default=300, help='hidden size in the model (default: 100)')
    parser.add_argument('--hidden_eg', type=int, default=100, help='hidden size in the edge generator (default: 100)')
    parser.add_argument('--num_layer', type=int, default=5,help='number of GNN message passing layers (default: 5).')
    parser.add_argument('--mask_hidden_dim', type=int, default=128, help='Hidden dimension for mask module')
    parser.add_argument('--mask_mlp_layers', type=int, default=3,help='Number of MLP layers in mask readout (default: 3)')
    parser.add_argument('--mask_gcn_layers', type=int, default=2,help='Number of GCN layers in mask module (default: 2)')
    parser.add_argument('--mask_dropout', type=float, default=0.0,help='Dropout rate for mask module (default: 0.0)')
    parser.add_argument('--mask_lr', type=float, default=0.001, help='Learning rate for mask module')
    parser.add_argument('--input_model_file', type=str, default = "", help='filename to read the model (if there is any)')
    parser.add_argument('--heterogeneity', type=str, default='label', choices=['label', 'size'],help='type of heterogeneity (label or size)')
    parser.add_argument('--generated_data_dir', type=str, default='',help='Directory containing generated molecule data')
    parser.add_argument('--gpu_id', type=int, default=1, help='GPU device ID (default: 0)')
    # 特征空间筛选参数
    parser.add_argument('--reasonable_logit_min', type=float, default=0.20, help='Minimum reasonable logit distance (default: 0.1)')
    parser.add_argument('--reasonable_logit_max', type=float, default=0.60, help='Maximum reasonable logit distance (default: 3.0)')
    parser.add_argument('--correct_start_ratio', type=float, default=0.15, help='Start ratio for selecting correct samples when many available (default: 0.25)')
    parser.add_argument('--incorrect_mid_ratio', type=float, default=0.9, help='Mid ratio for selecting incorrect samples (default: 0.5)')
    parser.add_argument('--edge_threshold', type=float, default=0.4, help='Threshold for edge mask binarization (default: 0.5)')
    parser.add_argument('--node_threshold', type=float, default=0.4, help='Threshold for node mask binarization (default: 0.5)')
    parser.add_argument('--penalty_weight', type=float, default=1e-3,help='Weight for gradient regularization penalty (default: 1e-3)')
    args = parser.parse_args()

    best_results = []
    test_client_results = []
    for seed in range(3):
        best_test_res, best_epoch, test_client_res = run(args, 42+seed)
        best_results.append(best_test_res)
        test_client_results.append(test_client_res)
    
    best_results = np.array(best_results)
    test_client_results = np.array(test_client_results)
    mean_result = np.mean(best_results)
    std_result = np.std(best_results)
    mean_test_client_result = np.mean(test_client_results)
    std_test_client_result = np.std(test_client_results)
    metric_name = 'ACC' if args.dataset_name in ['motif'] else 'MAE' if args.dataset_name in ['zinc'] else 'AUC' if args.dataset_name in ['hiv','bbbp','bace'] else 'AP' 
    print(f"Average {metric_name}: {mean_result:.5f} ± {std_result:.5f}")
    print(f"Average Test Client {metric_name}: {mean_test_client_result:.5f} ± {std_test_client_result:.5f}")