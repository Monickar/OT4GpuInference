def standard_ot_transport(mu, nu, cost_matrix, adj_matrix, model_path=None):
    """
    使用POT库实现标准最优传输算法：
    - 支持经典OT和正则化OT（Sinkhorn算法）
    - 适当处理归一化和放缩问题
    - 确保sum(gamma) == sum(mu)
    
    Args:
        mu: 源点分布
        nu: 目标点分布
        cost_matrix: 成本矩阵
        adj_matrix: 邻接矩阵（OT算法中不使用，但保留参数以保持接口一致）
        model_path: 模型路径（OT算法中不使用，但保留参数以保持接口一致）
        
    Returns:
        gamma: 传输矩阵
    """
    import numpy as np
    import ot  # POT库
    
    mu = np.asarray(mu)
    nu = np.asarray(nu)
    cost_matrix = np.asarray(cost_matrix)
    
    m, n = cost_matrix.shape
    
    # 保存原始总量用于后续放缩
    total_mu = mu.sum()
    total_nu = nu.sum()
    
    # 处理无效输入情况
    if total_mu <= 0 or total_nu <= 0:
        return np.zeros_like(cost_matrix)
    
    # === 1. 规范化输入数据 ===
    # 归一化分布（OT算法要求输入为概率分布）
    mu_norm = mu / total_mu
    nu_norm = nu / total_nu
    
    # === 2. 调用POT库计算最优传输计划 ===

    # # 方法1: 经典OT（精确求解，适用于小规模问题）
    # try:
    #     # 使用网络单纯形算法求解精确OT问题
    #     gamma_norm = ot.emd(mu_norm, nu_norm, cost_matrix)
    # except:
    #     # 如果精确解法失败（比如问题规模太大），回退到近似方法
    #     print("精确OT解法失败，使用Sinkhorn算法...")
        # 使用Sinkhorn算法（正则化OT）
        # reg参数控制正则化强度，值越小越接近精确OT解
    gamma_norm = ot.sinkhorn(mu_norm, nu_norm, cost_matrix, reg=1)
    
    # 方法2: Sinkhorn算法（正则化OT，适用于大规模问题）
    # Uncomment below to use Sinkhorn instead of exact OT
    # gamma_norm = ot.sinkhorn(mu_norm, nu_norm, cost_matrix, reg=0.01)
    
    # 方法3: 不平衡OT（当mu和nu总量差异很大时有用）
    # gamma_norm = ot.unbalanced.sinkhorn_unbalanced(
    #     mu_norm, nu_norm, cost_matrix, reg=0.01, reg_m=0.1, reg_d=0.1
    # )
    
    # === 3. 合法化处理（确保行和列约束） ===
    # 这一步在POT库的结果中通常不需要，因为它已经满足约束
    # 但为了保险起见，仍然执行这一步
    for i in range(m):
        row_sum = gamma_norm[i].sum()
        if row_sum > mu_norm[i] and row_sum > 1e-6:
            gamma_norm[i] *= mu_norm[i] / row_sum
    
    for j in range(n):
        col_sum = gamma_norm[:, j].sum()
        if col_sum > nu_norm[j] and col_sum > 1e-6:
            gamma_norm[:, j] *= nu_norm[j] / col_sum
    
    # === 4. 放缩回原始空间 ===
    # 放缩使得sum(gamma) == sum(mu)
    gamma = gamma_norm * total_mu
    
    # 验证结果
    print("gamma.sum():", gamma.sum(), "mu.sum():", mu.sum(), "nu.sum():", nu.sum())
    assert abs(gamma.sum() - total_mu) < 1e-6, f"总分配量 {gamma.sum()} 与总请求量 {total_mu} 不一致"
    
    return gamma