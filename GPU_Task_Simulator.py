import numpy as np
import random
import matplotlib.pyplot as plt
from typing import List, Dict, Any, Tuple
from collections import deque

class GPUTaskSimulator:
    """
    模拟GPU任务处理过程，基于已知的最优调度方案P，
    每个GPU服务器独立并行处理自己的任务队列，
    支持每个地区多个服务器，每个服务器可以并行处理多个任务
    """
    
    def __init__(self, 
                 # servers_per_region: List[int],     # 每个区域的服务器数量
                 region_gpu_resources: np.ndarray,  # 每个区域的GPU总处理能力
                 buffer_sizes: List[int] = None,    # 每个服务器的缓冲区大小（可选）
                 latency_matrix: np.ndarray = None, # 区域间的网络延迟矩阵
                 allocation_plan: np.ndarray = None,# 最优调度方案P
                 time_step=0, 
                 network_jitter_distribution: str = 'normal', 
                 jitter_params: Dict[str, Any] = {'mu': 0, 'sigma': 1.0}):
        """
        初始化模拟器
        
        参数:
            servers_per_region: 列表，每个区域的服务器数量
            region_gpu_resources: numpy数组，每个区域的GPU总处理能力 (flops)
            buffer_sizes: 列表，每个服务器的缓冲区大小（可同时处理的任务数），若为None则默认为2
            latency_matrix: numpy数组，区域间的网络延迟矩阵
            allocation_plan: numpy数组，最优调度方案P，P[i,j]表示从请求区域i分配到资源区域j的量
            time_step: 当前时间步，默认为0
        """
        self.servers_per_region = None  # 每个区域的服务器数量
        self.region_gpu_resources = region_gpu_resources  # 每个区域的GPU总资源
        self.latency_matrix = latency_matrix  # 延迟矩阵 (m x n)
        self.allocation_plan = allocation_plan  # 调度方案 (m x n)
        self.current_time_step = time_step  # 当前时间步

        n_server = len(region_gpu_resources)  # 区域数量
        servers_per_region = [300 for _ in range(n_server)]  # 每个地区服务器的数量
        
        # 计算服务器总数
        self.total_servers = sum(servers_per_region)
        
        # 创建服务器ID到区域ID的映射
        self.server_to_region = []
        for region_id, num_servers in enumerate(servers_per_region):
            self.server_to_region.extend([region_id] * num_servers)
        
        # 计算每个服务器的GPU资源（区域总资源平均分配）
        self.gpu_resources = np.zeros(self.total_servers)
        server_idx = 0
        for region_id, num_servers in enumerate(servers_per_region):
            # 区域内平均分配GPU资源
            server_gpu = region_gpu_resources[region_id] / num_servers
            for _ in range(num_servers):
                self.gpu_resources[server_idx] = server_gpu
                server_idx += 1
        
        # 设置每个服务器的缓冲区大小
        if buffer_sizes is None:
            # 默认每个服务器可以同时处理2个任务
            self.buffer_sizes = [20] * self.total_servers
        # else:
        #     # 如果提供了buffer_sizes但长度不够，则使用默认值填充
        #     if len(buffer_sizes) < self.total_servers:
        #         self.buffer_sizes = buffer_sizes + [2] * (self.total_servers - len(buffer_sizes))
        #     else:
        #         self.buffer_sizes = buffer_sizes[:self.total_servers]
        
        self.network_jitter_distribution = network_jitter_distribution
        self.jitter_params = jitter_params or {}
        
        # 初始化结果结构
        self.results = {
            'tasks': [],  # 所有任务的详细信息
            'server_queues': {},  # 每个服务器的任务队列
            'completion_times': [],  # 所有任务的完成时间
            'server_utilization': np.zeros(self.total_servers)  # 每个服务器的利用率
        }
    
    def sample_network_jitter(self) -> float:
        """根据指定分布采样网络扰动延迟"""
        dist = self.network_jitter_distribution
        params = self.jitter_params
        
        if dist == 'normal':
            mu = params.get('mu', 0)
            sigma = params.get('sigma', 1)
            return max(0.0, np.random.normal(mu, sigma))  # 延迟不能为负
        elif dist == 'exponential':
            lam = params.get('lam', 1.0)
            return np.random.exponential(1.0 / lam)
        elif dist == 'uniform':
            low = params.get('low', 0.0)
            high = params.get('high', 1.0)
            return np.random.uniform(low, high)
        else:
            return 0.0  # 默认无扰动

    def generate_request_queue(self, total_flops: float, min_task_size: float = 5.0, 
                             max_task_size: float = 10.0) -> List[float]:
        """
        将总flops分解为一系列独立任务
        
        参数:
            total_flops: 总的GPU资源请求量 (flops)
            min_task_size: 单个任务的最小大小
            max_task_size: 单个任务的最大大小
            
        返回:
            任务大小列表，总和等于total_flops
        """
        if total_flops <= 0:
            return []
            
        queue = []
        remaining = total_flops
        
        while remaining > 0:
            # 对于最后一个任务，确保正好达到总量
            if remaining <= max_task_size:
                task_size = remaining
            else:
                # 生成一个在最小值和最大值之间的随机任务大小
                task_size = min(random.uniform(min_task_size, max_task_size), remaining)
                
            queue.append(task_size)
            remaining -= task_size
            
        # 打乱队列使其更真实
        random.shuffle(queue)
        
        return queue
    
    def select_server_in_region(self, region_id: int) -> int:
        """
        在给定区域中选择一个服务器
        
        参数:
            region_id: 区域ID
            
        返回:
            选中的服务器ID
        """
        # 找出该区域中的所有服务器ID
        region_servers = [i for i, r in enumerate(self.server_to_region) if r == region_id]
        
        # 在该区域的服务器中随机选择一个
        # 这里可以添加更复杂的负载均衡策略
        return random.choice(region_servers)
    
    def simulate_parallel_processing(self) -> Dict:
        """
        模拟任务处理过程，每个GPU服务器独立并行处理多个任务
        
        返回:
            包含模拟结果的字典
        """
        # print("alloc", self.allocation_plan)

        m, n = self.allocation_plan.shape  # m个请求区域，n个资源区域
        
        # 初始化任务列表（按服务器分组）
        server_tasks = {j: [] for j in range(self.total_servers)}
        all_tasks = []
        task_id = 0
        
        # 步骤1: 根据分配方案，为每个区域生成任务队列
        for i in range(m):  # 遍历请求区域
            for j in range(n):  # 遍历资源区域
                if self.allocation_plan[i, j] > 0:
                    # 为此分配生成请求队列
                    request_queue = self.generate_request_queue(self.allocation_plan[i, j])
                    
                    # 将任务分配到该区域的服务器
                    for task_size in request_queue:
                        task_id += 1
                        
                        # 选择该区域中的一个服务器
                        server_id = self.select_server_in_region(j)
                        
                        task = {
                            'id': task_id,
                            'size': task_size,  # 任务大小 (flops)
                            'from_region': i,  # 请求来源区域
                            'to_region': j,  # 处理资源区域
                            'server_id': server_id,  # 处理服务器ID
                            'one_way_latency': self.latency_matrix[i, j],  # 单向延迟
                            'arrival_time': self.current_time_step,  # 任务到达时间
                            'network_arrival_time': self.current_time_step + self.latency_matrix[i, j] + self.sample_network_jitter() * 0.1,  # 网络到达时间（包括扰动）
                            'processing_start_time': 0,  # 任务开始处理时间（稍后设置）
                            'processing_end_time': 0,  # 任务处理结束时间（稍后设置）
                            'completion_time': 0,  # 任务完成时间（稍后设置）
                            'waiting_time': 0,  # 等待时间（稍后设置）
                            'processing_time': 0,  # 处理时间（稍后设置）
                            'total_time': 0,  # 总时间（稍后设置）
                            'time_step': self.current_time_step  # 添加时间片信息
                        }
                        
                        server_tasks[server_id].append(task)
                        all_tasks.append(task)
        
        # 步骤2: 对每个服务器上的任务按照到达时间排序
        for j in range(self.total_servers):
            server_tasks[j].sort(key=lambda x: x['network_arrival_time'])
        
        # 步骤3: 模拟每个服务器独立处理其任务队列
        for server_id in range(self.total_servers):
            if not server_tasks[server_id]:
                continue  # 跳过没有任务的服务器
                
            # 服务器处理能力
            processing_power = self.gpu_resources[server_id]
            
            # 服务器缓冲区大小
            buffer_size = self.buffer_sizes[server_id]
            
            # 初始化当前时间
            current_time = self.current_time_step
            
            # 初始化服务器的活动任务列表和结束时间
            active_tasks = []  # 当前正在处理的任务
            task_end_times = []  # 对应的任务结束时间
            
            # 处理队列中的所有任务
            task_queue = deque(server_tasks[server_id])
            
            while task_queue or active_tasks:
                # 检查是否有任务完成
                if active_tasks:
                    # 找到最早完成的任务
                    earliest_end_time = min(task_end_times)
                    earliest_idx = task_end_times.index(earliest_end_time)
                    
                    # 更新当前时间到最早任务完成时间
                    current_time = earliest_end_time
                    
                    # 标记任务完成
                    completed_task = active_tasks.pop(earliest_idx)
                    task_end_times.pop(earliest_idx)
                    
                    # 更新任务完成信息
                    completed_task['processing_end_time'] = current_time
                    completed_task['completion_time'] = current_time + completed_task['one_way_latency']
                    completed_task['total_time'] = completed_task['completion_time'] - completed_task['arrival_time']
                    completed_task['total_network_latency'] = 2 * completed_task['one_way_latency']
                    completed_task['inference_time'] = completed_task['processing_time']
                    completed_task['communication_time'] = completed_task['total_network_latency']
                
                # 尝试填充缓冲区直到满或队列为空
                while task_queue and len(active_tasks) < buffer_size:
                    next_task = task_queue.popleft()
                    
                    # 确保任务已到达
                    if next_task['network_arrival_time'] > current_time:
                        # 如果下一个任务还未到达，且没有活动任务，则跳转到其到达时间
                        if not active_tasks:
                            current_time = next_task['network_arrival_time']
                        else:
                            # 否则将任务放回队列前面，稍后处理
                            task_queue.appendleft(next_task)
                            break
                    
                    # 开始处理任务
                    next_task['processing_start_time'] = current_time
                    next_task['waiting_time'] = current_time - next_task['network_arrival_time']
                    
                    # 计算处理时间
                    processing_time = next_task['size'] / processing_power
                    next_task['processing_time'] = processing_time
                    
                    # 计算预期结束时间
                    end_time = current_time + processing_time
                    
                    # 添加到活动任务
                    active_tasks.append(next_task)
                    task_end_times.append(end_time)
                
                # 如果没有活动任务且队列不为空，跳转到下一个任务的到达时间
                if not active_tasks and task_queue:
                    current_time = max(current_time, task_queue[0]['network_arrival_time'])
        
        # 整合所有结果
        self.results['tasks'] = all_tasks
        self.results['completion_times'] = [task['completion_time'] for task in all_tasks]
        
        # 计算每个服务器的利用率
        if all_tasks:
            self.results['average_completion_time'] = np.mean(self.results['completion_times'])
            self.results['max_completion_time'] = np.max(self.results['completion_times'])
            
            # 计算服务器利用率
            for j in range(self.total_servers):
                server_tasks_j = [task for task in all_tasks if task['server_id'] == j]
                if server_tasks_j:
                    # 计算服务器的总工作时间
                    start_time = min(task['processing_start_time'] for task in server_tasks_j)
                    end_time = max(task['processing_end_time'] for task in server_tasks_j)
                    total_time = end_time - start_time
                    
                    # 计算处理时间总和（考虑并行处理）
                    # 这里采用更复杂的计算方式来考虑并行任务
                    busy_periods = []
                    sorted_tasks = sorted(server_tasks_j, key=lambda x: x['processing_start_time'])
                    
                    for task in sorted_tasks:
                        start = task['processing_start_time']
                        end = task['processing_end_time']
                        
                        # 检查是否与现有时间段重叠
                        merged = False
                        for i, (period_start, period_end) in enumerate(busy_periods):
                            # 如果有重叠，合并时间段
                            if max(start, period_start) <= min(end, period_end):
                                busy_periods[i] = (min(start, period_start), max(end, period_end))
                                merged = True
                                break
                        
                        # 如果没有重叠，添加新时间段
                        if not merged:
                            busy_periods.append((start, end))
                    
                    # 计算忙碌时间总和
                    busy_time = sum(end - start for start, end in busy_periods)
                    
                    # 计算利用率
                    self.results['server_utilization'][j] = busy_time / total_time if total_time > 0 else 0
        
        # 新增：添加各时间指标的列表，用于后续CDF分析
        self.results['inference_times'] = [task['inference_time'] for task in all_tasks]
        self.results['communication_times'] = [task['communication_time'] for task in all_tasks]
        self.results['waiting_times'] = [task['waiting_time'] for task in all_tasks]
        self.results['total_times'] = [task['total_time'] for task in all_tasks]
        
        return self.results
    
    def visualize_results(self, time_slot):
        """
        可视化模拟结果
        
        参数:
            time_slot: 时间槽标识，用于文件命名
            
        返回:
            图表对象字典
        """
        if not self.results['tasks']:
            raise ValueError("请先运行simulate_parallel_processing()方法生成结果")
            
        figures = {}
        
        # 1. 甘特图：显示每个服务器上的任务处理情况
        fig1, ax1 = plt.subplots(figsize=(14, 8))
        
        # 为每个服务器分配一个y位置
        server_positions = np.arange(self.total_servers)
        
        # 为每个任务绘制一个横条
        for task in self.results['tasks']:
            server_id = task['server_id']
            start_time = task['processing_start_time']
            end_time = task['processing_end_time']
            duration = end_time - start_time
            
            # 在甘特图上添加任务
            ax1.barh(
                server_positions[server_id], 
                duration, 
                left=start_time, 
                height=0.5, 
                alpha=0.8,
                color=plt.cm.tab10(task['from_region'] % 10),  # 根据来源区域着色
                edgecolor='black'
            )
            
            # 添加任务ID标签
            if duration > 0.5:  # 只在较长的任务上添加标签
                ax1.text(
                    start_time + duration/2, 
                    server_positions[server_id], 
                    f"{task['id']}",
                    ha='center', 
                    va='center',
                    fontsize=8
                )
        
        # 设置图表标题和标签
        ax1.set_title('Server Task Gantt Chart')
        ax1.set_xlabel('Time')
        ax1.set_ylabel('Server ID')
        ax1.set_yticks(server_positions)
        
        # 为服务器添加标签，包含区域信息和处理能力
        server_labels = [f'Server {j} (Region {self.server_to_region[j]}, {self.gpu_resources[j]:.2f} FLOPS, Buffer: {self.buffer_sizes[j]})' 
                        for j in range(self.total_servers)]
        ax1.set_yticklabels(server_labels)
        ax1.grid(axis='x', linestyle='--', alpha=0.7)
        
        figures['gantt_chart'] = fig1
        
        # 2. 任务时间构成
        fig2, ax2 = plt.subplots(figsize=(14, 6))
        
        # 收集任务的各个时间组成部分
        task_ids = [task['id'] for task in self.results['tasks']]
        network_times = [task['total_network_latency'] for task in self.results['tasks']]
        waiting_times = [task['waiting_time'] for task in self.results['tasks']]
        processing_times = [task['processing_time'] for task in self.results['tasks']]
        
        # 绘制堆叠条形图
        ax2.bar(task_ids, network_times, label='Network Delay', alpha=0.7)
        ax2.bar(task_ids, waiting_times, bottom=network_times, label='Waiting Time', alpha=0.7)
        ax2.bar(task_ids, processing_times, bottom=[a+b for a,b in zip(network_times, waiting_times)], label='GPU Processing Time', alpha=0.7)
        
        ax2.set_title('Composition of Task Time')
        ax2.set_xlabel('Task ID')
        ax2.set_ylabel('Time (s)')  
        ax2.legend()
        ax2.grid(axis='y', linestyle='--', alpha=0.7)
        
        # 如果任务数量过多，只显示部分刻度
        if len(task_ids) > 20:
            ax2.set_xticks(task_ids[::len(task_ids)//10])
        
        figures['task_time_composition'] = fig2
        
        # 3. 服务器利用率
        fig3, ax3 = plt.subplots(figsize=(14, 6))
        
        # 绘制服务器利用率，按区域分组
        region_colors = plt.cm.tab10.colors
        bar_positions = np.arange(self.total_servers)
        
        # 为每个服务器绘制利用率
        bars = ax3.bar(
            bar_positions, 
            self.results['server_utilization'] * 100,  # 转换为百分比
            alpha=0.8,
            color=[region_colors[self.server_to_region[j] % len(region_colors)] for j in range(self.total_servers)]
        )
        
        # 添加区域分隔线和标签
        prev_region = -1
        for i, region in enumerate(self.server_to_region):
            if region != prev_region:
                if i > 0:
                    ax3.axvline(x=i-0.5, color='black', linestyle='--', alpha=0.5)
                ax3.text(
                    i, 
                    -5, 
                    f"Region {region}", 
                    ha='center', 
                    va='top', 
                    fontweight='bold'
                )
                prev_region = region
        
        ax3.set_title('Server Utilization by Region')
        ax3.set_xlabel('Server ID')
        ax3.set_ylabel('Utilization (%)')
        ax3.set_xticks(bar_positions)
        ax3.set_xticklabels([f'S{j}' for j in range(self.total_servers)])
        ax3.set_ylim(0, 100)
        ax3.grid(axis='y', linestyle='--', alpha=0.7)
        
        # 添加服务器能力和缓冲区大小标签
        for i, bar in enumerate(bars):
            ax3.text(
                bar.get_x() + bar.get_width()/2,
                5,
                f"{self.gpu_resources[i]:.1f}F/B{self.buffer_sizes[i]}",
                ha='center',
                va='bottom',
                fontsize=8,
                rotation=90
            )
        
        figures['server_utilization'] = fig3
        
        # 4. 任务完成时间直方图
        fig4, ax4 = plt.subplots(figsize=(12, 6))
        
        ax4.hist(self.results['completion_times'], bins=20, alpha=0.7)
        ax4.axvline(self.results['average_completion_time'], color='r', linestyle='--', 
                   label=f'Avg: {self.results["average_completion_time"]:.2f}')
        ax4.axvline(self.results['max_completion_time'], color='g', linestyle='--', 
                   label=f'Max: {self.results["max_completion_time"]:.2f}')
        ax4.set_title('Task Completion Time Distribution')
        ax4.set_xlabel('Completion Time (s)')
        ax4.set_ylabel('Frequency')
        ax4.legend()
        ax4.grid(True, linestyle='--', alpha=0.7)
        
        figures['completion_time_histogram'] = fig4
        
        # 5. 区域间任务流向可视化
        fig5, ax5 = plt.subplots(figsize=(10, 8))
        
        # 创建区域间任务流矩阵
        m, n = self.latency_matrix.shape
        flow_matrix = np.zeros((m, n))
        
        # 统计每个区域间的任务数量
        for task in self.results['tasks']:
            from_region = task['from_region']
            to_region = task['to_region']
            flow_matrix[from_region, to_region] += 1
        
        # 绘制热图
        im = ax5.imshow(flow_matrix, cmap='YlOrRd')
        
        # 添加标签
        ax5.set_title('Task Flow Between Regions')
        ax5.set_xlabel('Resource Region')
        ax5.set_ylabel('Request Region')
        
        # 添加颜色条
        plt.colorbar(im, ax=ax5, label='Number of Tasks')
        
        # 添加数字标签
        for i in range(m):
            for j in range(n):
                if flow_matrix[i, j] > 0:
                    ax5.text(j, i, f"{int(flow_matrix[i, j])}", 
                            ha='center', va='center', 
                            color='black' if flow_matrix[i, j] < flow_matrix.max()/2 else 'white')
        
        # 设置刻度
        ax5.set_xticks(np.arange(n))
        ax5.set_yticks(np.arange(m))
        ax5.set_xticklabels([f'R{j}' for j in range(n)])
        ax5.set_yticklabels([f'R{i}' for i in range(m)])
        
        figures['region_flow'] = fig5

        # 保存所有图片
        import os
        # 创建文件夹
        if not os.path.exists('./proc/' + f"{time_slot}"):
            os.makedirs('./proc/' + f"{time_slot}")

        # 保存所有图片
        for fig_name, fig in figures.items():
            fig.savefig(f"./proc/{time_slot}/{fig_name}.png")

        # 关闭所有图表
        plt.close('all')
        # 清除图表对象  
        for fig_name, fig in figures.items():
            plt.close(fig)
        
        return figures


def example_usage():

    # 每个区域的GPU总处理能力
    region_gpu_resources = np.array([2.2, 4.5, 3.8])  # 3个区域的总GPU能力
    
    
    # 4个请求区域到3个资源区域的延迟矩阵
    latency_matrix = np.array([
        [10.0, 50.0, 100.0],  # 请求区域0到各资源区域的延迟
        [40.0, 20.0, 80.0],   # 请求区域1到各资源区域的延迟
        [90.0, 60.0, 30.0],   # 请求区域2到各资源区域的延迟
        [60.0, 40.0, 70.0]    # 请求区域3到各资源区域的延迟
    ])

    latency_matrix = 0.1 * latency_matrix  # 将延迟矩阵缩放到合理范围
    
    # 假设已经得到的最优调度方案P
    allocation_plan = np.array([
        [40.0, 10.0, 0.0],    # 请求区域0的分配
        [5.0, 25.0, 0.0],     # 请求区域1的分配
        [0.0, 10.0, 50.0],    # 请求区域2的分配
        [10.0, 30.0, 0.0]     # 请求区域3的分配
    ])
    
    # 创建模拟器并运行
    simulator = GPUTaskSimulator(
        region_gpu_resources=region_gpu_resources,
        latency_matrix=latency_matrix,
        allocation_plan=allocation_plan
    )
    
    # 打印每个服务器的处理能力（区域总能力均分）
    print("服务器处理能力分配:")
    for i, capacity in enumerate(simulator.gpu_resources):
        region = simulator.server_to_region[i]
        print(f"服务器 {i} (区域 {region}): {capacity:.2f} FLOPS, 缓冲区大小: {simulator.buffer_sizes[i]}")
    
    results = simulator.simulate_parallel_processing()
    
    # 打印一些基本结果
    print(f"总任务数: {len(results['tasks'])}")
    print(f"平均完成时间: {results['average_completion_time']:.2f}")
    print(f"最长完成时间: {results['max_completion_time']:.2f}")
    print(f"服务器利用率: {results['server_utilization']}")
    
    # 打印每个服务器的任务数
    server_task_counts = {}
    for task in results['tasks']:
        server = task['server_id']
        server_task_counts[server] = server_task_counts.get(server, 0) + 1
    
    print("\n每个服务器的任务数:")
    for server, count in sorted(server_task_counts.items()):
        region = simulator.server_to_region[server]
        print(f"服务器 {server} (区域 {region}): {count} 任务")
    
    # 打印前几个任务的详细信息
    print("\n前5个任务的详细信息:")
    for i, task in enumerate(results['tasks'][:5]):
        print(f"任务 {task['id']}:")
        print(f"  大小: {task['size']:.2f} FLOPS")
        print(f"  来源区域: {task['from_region']}")
        print(f"  处理区域: {task['to_region']}")
        print(f"  处理服务器: {task['server_id']}")
        print(f"  网络延迟: {task['total_network_latency']:.2f}")
        print(f"  等待时间: {task['waiting_time']:.2f}")
        print(f"  处理时间: {task['processing_time']:.2f}")
        print(f"  总时间: {task['total_time']:.2f}")
    
    # 可视化结果
    figures = simulator.visualize_results("example")
    
    return simulator, results, figures

if __name__ == "__main__":
    # 设置随机种子以获得可重复的结果
    random.seed(42)
    
    # 运行示例
    simulator, results, figures = example_usage()
    
    # 显示所有图表
    plt.show()