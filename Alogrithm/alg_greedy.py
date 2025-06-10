import numpy as np

def greedy_transport_with_queue(mu, nu, cost_matrix, adj_matrix, model_path=None):
    """
    分配 GPU 请求：
    - 基于本地和临近 GPU 资源的比例进行分配
    - 首先找到本地和临近节点
    - 然后根据这些节点在 nu 中的资源比例分配 mu
    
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
        
        # 计算可用节点的总资源
        available_resources = np.array([nu[j] for j in available_nodes_sorted])
        total_available = available_resources.sum()
        
        if total_available < 1e-6:  # 如果总可用资源接近于0
            # 全部分配给本地
            gamma[i, i] += mu[i]
        else:
            # 根据资源比例分配请求
            resource_ratio = available_resources / total_available
            
            # 按照资源比例分配请求
            for idx, j in enumerate(available_nodes_sorted):
                allocation = mu[i] * resource_ratio[idx]
                gamma[i, j] += allocation
    
    # 验证结果：确保 sum(gamma) == sum(mu)
    total_gamma = gamma.sum()
    assert abs(total_gamma - total_mu) < 1e-6, f"总分配量 {total_gamma} 与总请求量 {total_mu} 不一致"
    
    return gamma

def greedy_transport_fast(mu, nu, cost_matrix, adj_matrix, model_path=None):
    
    """
    基于行排序的贪心算法，降低时间复杂度。
    """ 
    
    gamma = np.zeros_like(cost_matrix)
    mu_remaining = mu.copy()
    nu_remaining = nu.copy()
    m, n = cost_matrix.shape

    # 对每一行按成本升序排列目标索引
    sorted_cols = np.argsort(cost_matrix, axis=1)

    for i in range(m):
        for idx in range(n):
            j = sorted_cols[i, idx]
            if nu_remaining[j] <= 1e-6 or mu_remaining[i] <= 1e-6:
                continue  # 当前目标已耗尽或源已耗尽，跳过
            alloc = min(mu_remaining[i], nu_remaining[j])
            gamma[i, j] += alloc
            mu_remaining[i] -= alloc
            nu_remaining[j] -= alloc
            if mu_remaining[i] < 1e-6:
                break  # 当前源已耗尽，跳出内层循环

    return gamma

def greedy_local_transport(mu, nu, cost_matrix, adj_matrix, model_path=None):
    """
    仅本地处理请求，忽略邻近 GPU 的协助。
    """
    m, n = cost_matrix.shape
    gamma = np.zeros_like(cost_matrix)
    mu_remaining = mu.copy()
    nu_remaining = nu.copy()

    for i in range(m):
        remaining = float(mu_remaining[i])  # 确保是标量
        
        # 本地 GPU 优先处理
        if nu_remaining[i] > 1e-6:
            alloc = min(float(remaining), float(nu_remaining[i]))  # 转换为标量
            gamma[i, i] += alloc
            nu_remaining[i] -= alloc
            remaining -= alloc
            if remaining < 1e-6:
                continue

    # 放缩 gamma, 使得 sum(gamma) == sum(mu)
    for i in range(m):
        row_sum = gamma[i].sum()
        if row_sum > mu[i] and row_sum > 1e-6:
            gamma[i] *= mu[i] / row_sum
    
    sum_gamma = gamma.sum()
    sum_mu = mu.sum()
    gamma = gamma * (sum_mu / sum_gamma)  # 放缩回原始空间


    return gamma