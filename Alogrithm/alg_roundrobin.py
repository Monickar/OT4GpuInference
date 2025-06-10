
import numpy as np

def greedy_transport_round_robin(mu, nu, cost_matrix, adj_matrix, model_path=None):
    """
    使用 Round Robin 机制处理请求：
    - 本地 GPU 先处理
    - 邻居 GPU 轮询处理剩余请求
    - 剩余全部交由本地 GPU 排队处理（即使当前资源不足）

    返回每个 GPU 地区最终处理的请求总量（包括排队部分）
    """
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


    m, n = cost_matrix.shape
    gamma = np.zeros_like(cost_matrix)
    mu_remaining = mu_norm.copy()
    nu_remaining = nu_norm.copy()

    for i in range(m):
        remaining = mu_remaining[i]

        # Step 1: 本地 GPU 先处理
        if nu_remaining[i] > 1e-6:
            alloc = min(remaining, nu_remaining[i])
            gamma[i, i] += alloc
            nu_remaining[i] -= alloc
            remaining -= alloc
            if remaining < 1e-6:
                continue

        # Step 2: 邻居轮询分配剩余请求
        neighbors = [j for j in range(n) if adj_matrix[i][j] == 1 and j != i]
        neighbor_count = len(neighbors)
        if neighbor_count > 0:
            rr_index = 0
            while remaining > 1e-6 and any(nu_remaining[j] > 1e-6 for j in neighbors):
                j = neighbors[rr_index % neighbor_count]
                if nu_remaining[j] > 1e-6:
                    alloc = min(remaining, nu_remaining[j])
                    gamma[i, j] += alloc
                    nu_remaining[j] -= alloc
                    remaining -= alloc
                rr_index += 1

        # Step 3: 本地排队处理剩余请求
        if remaining > 1e-6:
            gamma[i, i] += remaining
            remaining = 0.0

    # 计算每个 GPU 地区的总处理量（列求和）

    # 将 gamma 放缩到 sum(mu) 的空间
    if gamma.sum() > 0:
        gamma = gamma * (total_mu / gamma.sum())
    else:
        gamma = np.zeros_like(gamma)
    
    return gamma

def pure_random_transport(mu, nu, cost_matrix, adj_matrix, model_path=None):
    """
    纯随机分配 GPU 请求：
    - 直接生成随机的 gamma 矩阵
    - 放缩使得 sum(gamma) == sum(mu)
    - 最简单、最高效的随机基准
    """
    import numpy as np
    
    mu = np.asarray(mu)
    nu = np.asarray(nu)
    
    m, n = cost_matrix.shape
    
    # 计算总请求量
    total_mu = mu.sum()
    
    # 直接生成随机矩阵
    gamma = np.random.random((m, n))
    
    # 确保每行至少有一个非零值（防止某些行全为0）
    for i in range(m):
        if mu[i] > 0 and gamma[i].sum() == 0:
            # 如果该行有请求但随机生成的全为0，则随机选择一个节点设为非零
            gamma[i, np.random.randint(0, n)] = 1.0
    
    # 放缩矩阵，使得 sum(gamma) == sum(mu)
    if gamma.sum() > 0:
        gamma = gamma * (total_mu / gamma.sum())
    else:
        # 极端情况：如果随机生成的矩阵全为0，则使用均匀分配
        gamma = np.ones_like(gamma) * (total_mu / (m * n))
    
    # 验证结果
    assert abs(gamma.sum() - total_mu) < 1e-6, f"总分配量 {gamma.sum()} 与总请求量 {total_mu} 不一致"
    
    return gamma

def round_robin_transport_with_queue(mu, nu, cost_matrix, adj_matrix, model_path=None):
    """
    分配 GPU 请求：
    - 基于本地和临近 GPU 资源的比例进行分配
    - 首先找到本地和临近节点
    - 然后根据这些节点在 nu 中轮询分配
    
    确保 sum(gamma) == sum(mu)
    """
    import numpy as np
    
    mu = np.asarray(mu)
    nu = np.asarray(nu)
    cost_matrix = np.asarray(cost_matrix)
    adj_matrix = np.asarray(adj_matrix)
    
    m, n = cost_matrix.shape
    gamma = np.zeros_like(cost_matrix)
    
    # 计算总请求量，用于后续验证
    total_mu = mu.sum()
    
    for i in range(m):
        if mu[i] < 1e-6:  # 如果该地区没有请求，跳过
            continue
            
        # 找到本地和临近节点
        neighbors = [j for j in range(n) if adj_matrix[i][j] == 1 and j != i]
        available_nodes = [i] + neighbors  # 本地节点 + 临近节点
        
        # 按照成本矩阵排序可用节点
        available_nodes_sorted = sorted(available_nodes, key=lambda j: cost_matrix[i][j])

        # 打乱顺序
        np.random.shuffle(available_nodes_sorted)
        
        # 计算可用节点的总资源
        available_resources = np.array([nu[j] for j in available_nodes_sorted])
        total_available = available_resources.sum()
        
        if total_available < 1e-6:  # 如果总可用资源接近于0
            # 全部分配给本地
            gamma[i, i] += mu[i]
        else:
            # 根据资源比例分配请求
            resource_ratio = available_resources / total_available
            
            # 按附近节点轮询分配
            for idx, j in enumerate(available_nodes_sorted):
                random_int = np.random.randint(0, len(available_nodes_sorted))
                idx = (idx + random_int) % len(available_nodes_sorted)
                allocation = mu[i] * resource_ratio[idx]
                gamma[i, j] += allocation
    
    # 验证结果：确保 sum(gamma) == sum(mu)
    
    total_gamma = gamma.sum()
    gamma = gamma * (total_mu / total_gamma)

    total_gamma = gamma.sum()

    assert abs(total_gamma - total_mu) < 1e-6, f"总分配量 {total_gamma} 与总请求量 {total_mu} 不一致"
    
    return gamma