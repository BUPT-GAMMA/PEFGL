import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, GCNConv
from model import GNN

class MLPReadout(nn.Module):
    def __init__(self, input_dim, output_dim, L=3):
        super().__init__()
        list_FC_layers = [nn.Linear(input_dim//2**l, input_dim//2**(l+1), bias=True) for l in range(L)]
        batch_norms = [nn.BatchNorm1d(input_dim//2**(l+1)) for l in range(L)]
        list_FC_layers.append(nn.Linear(input_dim//2**L, output_dim, bias=True))
        self.FC_layers = nn.ModuleList(list_FC_layers)
        self.batch_norms = nn.ModuleList(batch_norms)
        self.L = L
        
    def forward(self, x):
        y = x
        for l in range(self.L):
            y = self.FC_layers[l](y)
            y = self.batch_norms[l](y)
            y = F.relu(y)
        y = self.FC_layers[self.L](y)
        return y

class SimpleMolecularMask(nn.Module):
    def __init__(self, input_dim, hidden_dim=64,num_gcn_layers=2,dropout=0.0,mlp_layers=3):
        super().__init__()
        self.dropout = dropout
        self.hidden_dim = hidden_dim
        self.num_gcn_layers = num_gcn_layers
        self.mlp_layers = mlp_layers
        self.embedding_h = nn.Linear(input_dim, hidden_dim)
        self.in_feat_dropout = nn.Dropout(0.1) 
        
        self.gcn_layers = nn.ModuleList()
        for i in range(num_gcn_layers):
            self.gcn_layers.append(GCNConv(hidden_dim, hidden_dim))
        
        self.sigmoid = nn.Sigmoid()
        self.mlp = MLPReadout(hidden_dim * 2, 1,L=mlp_layers)
        self.node_mlp = MLPReadout(hidden_dim, 1,L=mlp_layers)
    
    def forward(self, data):
        x = data.x.float()
        edge_index = data.edge_index
        
        h = self.embedding_h(x)
        h = self.in_feat_dropout(h)
        for i, gcn in enumerate(self.gcn_layers):
            h = F.relu(gcn(h, edge_index))
            if i < len(self.gcn_layers) - 1:
                h = F.dropout(h, p=self.dropout, training=self.training)
        
        node_score = self.node_mlp(h)
        node_score = self.sigmoid(node_score)
        
        if edge_index.size(1) > 0:
            row, col = edge_index
            edge_features = torch.cat([h[row], h[col]], dim=1)
            edge_score = self.mlp(edge_features)
            edge_score = self.sigmoid(edge_score)
        else:
            edge_score = None
            
        return edge_score, node_score  




class FedGNN(nn.Module):
    def __init__(self, dataset, hidden_channels, num_layer=5, JK="last"):
        super(FedGNN, self).__init__()
        if dataset.mol_name == 'sider':
            out_channels = 27  
        elif dataset.mol_name == 'clintox':
            out_channels = 2   
        elif dataset.mol_name == 'TOX21':
            out_channels = 12  
        else: 
            out_channels = 1
        self.gnn = GNN(num_layer=num_layer, emb_dim=hidden_channels, JK=JK, drop_ratio=0.5, gnn_type="gin")
        self.pool = global_mean_pool
        self.graph_pred_linear = nn.Linear(hidden_channels, out_channels)
        self.device = None

    def forward(self, data, edge_mask=None, atom_mask=None):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        
        if atom_mask is not None:
            x = x * atom_mask

        node_representation = self.gnn(x, edge_index, edge_attr,edge_mask=edge_mask)

        return self.graph_pred_linear(self.pool(node_representation, batch))
    
    def load_pretrained(self, model_file, gpu_id):
        self.gnn.load_state_dict(torch.load(model_file, map_location=f'cuda:{gpu_id}'))    

    def get_embeddings(self, data, atom_mask=None):
        x = data.x
        if atom_mask is not None:
            x = x * atom_mask
            
        node_representation = self.gnn(x, data.edge_index, data.edge_attr)
        graph_embedding = self.pool(node_representation, data.batch)
        return graph_embedding    
