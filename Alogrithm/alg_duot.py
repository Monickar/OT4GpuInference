def deep_learning_transport_legal(mu, nu, cost_matrix, adj_matrix, model_path=None):
    import numpy as np
    import torch
    import torch.nn as nn
    from model import OTNet
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    mu = np.asarray(mu)
    nu = np.asarray(nu)
    cost_matrix = np.asarray(cost_matrix) * 0.1
    adj_matrix = np.asarray(adj_matrix)
    
    m, n = cost_matrix.shape
    assert m == n, "目前仅支持 m == n 的情形"
    
    # === 1. 按照训练集中的方式归一化 mu 与 nu ===
    total_mu = mu.sum()
    total_nu = nu.sum()
    
    # 如训练集中一样，缩放 mu 使其总和与 nu 的总和一致
    if total_mu > 0 and total_nu > 0:  # 防止除零错误
        mu_scaled = mu * (total_nu / total_mu)
    else:
        mu_scaled = mu
    
    # 归一化处理，使总和为1
    mu_norm = mu_scaled / mu_scaled.sum() if mu_scaled.sum() > 0 else mu_scaled
    nu_norm = nu / nu.sum() if nu.sum() > 0 else nu
    
    # === 2. 构造输入张量（添加 batch 维度） ===
    mu_tensor = torch.tensor(mu_norm, dtype=torch.float32).unsqueeze(0).to(device)     # shape: (1, m)
    nu_tensor = torch.tensor(nu_norm, dtype=torch.float32).unsqueeze(0).to(device)     # shape: (1, n)
    T_latency = torch.tensor(cost_matrix, dtype=torch.float32).unsqueeze(0).to(device) # shape: (1, m, n)
    
    # 处理能力（如果需要，应该使用与训练时相同的处理方式）
    T_proc = torch.tensor(np.random.uniform(1, 1, 25).astype(np.float32), dtype=torch.float32).unsqueeze(0).to(device)  # shape: (1, m)
    
    # === 3. 模型预测 ===
    model = OTNet(n_sources=m, n_targets=n).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    with torch.no_grad():
        gamma_pred = model(T_proc, T_latency, mu_tensor, nu_tensor)  # (1, m, n)
    
    gamma_norm = gamma_pred.squeeze(0).cpu().numpy()  # shape: (m, n)
    
    # === 4. 合法化处理 ===
    for i in range(m):
        row_sum = gamma_norm[i].sum()
        if row_sum > mu_norm[i] and row_sum > 1e-6:
            gamma_norm[i] *= mu_norm[i] / row_sum
    for j in range(n):
        col_sum = gamma_norm[:, j].sum()
        if col_sum > nu_norm[j] and col_sum > 1e-6:
            gamma_norm[:, j] *= nu_norm[j] / col_sum
    
    # === 5. 放缩回原始空间 ===
    # 由于 保证 gamma.sum == mu.sum
    gamma = gamma_norm * (total_mu / gamma_norm.sum()) if gamma_norm.sum() > 0 else gamma_norm

    # gamma 之和 mu 之和
    print("gamma.sum():", gamma.sum(), "mu.sum():", mu.sum(), "nu.sum():", nu.sum())
    
    return gamma

