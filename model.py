import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

class OTNet(nn.Module):
    def __init__(self, n_sources, n_targets, hidden_dims=[256, 128]):
        super(OTNet, self).__init__()
        self.n_sources = n_sources
        self.n_targets = n_targets
        
        # 输入维度计算
        input_dim = n_sources + (n_sources * n_targets) + n_sources + n_targets
        
        # 定义网络层
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, n_sources * n_targets))
        layers.append(nn.Softplus())  # 保证输出非负
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, T_proc, T_latency, mu, nu):
        # 展平输入
        T_proc_flat = T_proc.view(T_proc.size(0), -1)            # (batch, n_sources)
        T_latency_flat = T_latency.view(T_latency.size(0), -1)  # (batch, n_sources * n_targets)
        mu_flat = mu.view(mu.size(0), -1)                       # (batch, n_sources)
        nu_flat = nu.view(nu.size(0), -1)                        # (batch, n_targets)
        
        # 拼接所有特征
        x = torch.cat([T_proc_flat, T_latency_flat, mu_flat, nu_flat], dim=1)  # (batch, input_dim)
        
        # 前向传播
        gamma_flat = self.net(x)  # (batch, n_sources * n_targets)
        gamma = gamma_flat.view(-1, self.n_sources, self.n_targets)  # (batch, S, T)
        return gamma

