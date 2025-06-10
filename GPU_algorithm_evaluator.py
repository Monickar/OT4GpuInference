import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from typing import Dict, List, Tuple, Any, Callable
import time
import pandas as pd
from collections import defaultdict
import os, json
from scipy.stats import entropy
from copy import deepcopy

class GPUResourceAllocationEvaluator:
    """
    评估GPU资源分配算法的Pipeline类
    整合环境设置、算法分配和GPU服务器处理模拟三个组件
    """
    
    def __init__(self, environment_setup, allocation_algorithm, gpu_server_processor, network_jitter_distribution='normal'):
        """
        初始化评估器
        
        参数:
            environment_setup: 环境设置组件，负责从拓扑文件加载数据并生成所需矩阵
            allocation_algorithm: 资源分配算法组件，负责生成分配矩阵P
            gpu_server_processor: GPU服务器处理组件，负责模拟任务处理过程
        """
        self.environment_setup = environment_setup
        self.allocation_algorithm = allocation_algorithm
        self.gpu_server_processor = gpu_server_processor
        
        # 运行环境和结果数据
        self.gpu_resources = None
        self.request_matrix = None
        self.latency_matrix = None
        self.adjacent_matrix = None
        self.regions = None
        self.time_steps = None
        self.network_jitter_distribution = network_jitter_distribution
        self.topology_file = None
        
        # 评估结果
        self.results = {
            'allocation_plans': [],          # 每个时间片的分配矩阵
            'processing_results': [],        # 每个时间片的处理结果
            'total_tasks': 0,                # 总任务数
            'completed_tasks': 0,            # 完成任务数
            'average_completion_time': 0,    # 平均完成时间
            'max_completion_time': 0,        # 最长完成时间
            'average_waiting_time': 0,       # 平均等待时间
            'average_utilization': 0,        # 平均GPU利用率
            'time_step_metrics': [],         # 每个时间片的详细指标
            'execution_time': 0              # 算法执行时间
        }
    
    def load_environment(self, topology_file, num_time_steps=24):
        """
        加载环境数据
        
        参数:
            topology_file: 拓扑文件路径（.gml文件）
            num_time_steps: 时间片数量
            
        返回:
            self: 支持链式调用
        """
        print(f"Loading environment from {topology_file}...")

        self.topology_file = topology_file
        
        # 调用环境设置组件获取所需数据
        env_data, sim = self.environment_setup(topology_file, num_time_steps)
        
        # 解析环境数据
        self.gpu_resources = sim.gpu_sources_matrix[0]  # GPU资源分布
        self.request_matrix = sim.demand_matrix  # n x t
        self.latency_matrix = sim.latency_matrix  # n x n
        self.adjacent_matrix = sim.adjacency_matrix  # n x n
        self.regions = sim.regions  # 区域信息
        self.time_steps = num_time_steps

        # 对 latency_matrix 归一化处理
        self.latency_matrix = self.latency_matrix / np.max(self.latency_matrix) if np.max(self.latency_matrix) > 0 else self.latency_matrix

        self.latency_matrix = self.latency_matrix * 0.01

        
        print(f"Environment loaded with {len(self.regions)} regions and {self.time_steps} time steps")

        # Print matrix shapes for debugging
        print(f"GPU Resources: {self.gpu_resources.shape}")
        print(f"Request Matrix: {self.request_matrix.shape}")
        print(f"Latency Matrix: {self.latency_matrix.shape}")
        print(f"Adjacent Matrix: {self.adjacent_matrix.shape}")

        
        return self
    
 
    def run_evaluation(self, algorithm_name):
        """
        运行评估过程
        
        参数:
            algorithm_name: 用于记录的算法名称
            
        返回:
            results: 评估结果
        """
        if self.gpu_resources is None:
            raise ValueError("Please load environment first using load_environment()")
        
        print(f"Starting evaluation for algorithm: {algorithm_name}")
        start_time = time.time()
        
        # 初始化结果存储
        self.results['allocation_plans'] = []
        self.results['processing_results'] = []
        self.results['time_step_metrics'] = []
        self.results['resource_distribution'] = []  # 新增：存储资源分布信息
        all_tasks = []
        
        # 新增：创建用于保存所有任务详细信息的列表
        all_task_details = []

        model_path = f'./models/{algorithm_name}_{self.topology_file}_otnet_model.pth'
        
        # 按时间片处理
        for t in range(self.time_steps):
            # 获取当前时间片的请求
            current_requests = self.request_matrix[:, t]
            
            print(f"Processing time step {t+1}/{self.time_steps}...")
            
            # 1. 调用分配算法为当前时间片生成分配矩阵P
            allocation_plan = self.allocation_algorithm(
                current_requests,          # 当前时间片的请求
                self.gpu_resources,        # GPU资源分布
                self.latency_matrix,       # 延迟矩阵
                self.adjacent_matrix,      # 邻接矩阵
                model_path,  # 网络抖动分布
            )

            # sum allocation_plan
            print(f"Allocation plan sum for time step {t}: {np.sum(allocation_plan)}")
            
            # 保存分配矩阵
            self.results['allocation_plans'].append(allocation_plan)
            
            # 计算请求与资源之间的分布关系
            m = len(current_requests)  # 请求区域数量
            n = len(self.gpu_resources)  # 资源区域数量
            
            # 计算总请求资源和总GPU资源
            total_requested = np.sum(current_requests)
            total_gpu_resources = np.sum(self.gpu_resources)
            
            # 计算比值 (请求/资源)
            request_to_resource_ratio = total_requested / total_gpu_resources if total_gpu_resources > 0 else 0
            
            # 计算请求分布与资源分布之间的KL散度
            # 归一化处理
            if total_requested > 0 and total_gpu_resources > 0:
                req_dist = current_requests / total_requested
                gpu_dist = self.gpu_resources / total_gpu_resources
                
                # 添加一个小值避免零值
                epsilon = 1e-10
                req_dist = req_dist + epsilon
                gpu_dist = gpu_dist + epsilon
                
                # 重新归一化
                req_dist = req_dist / np.sum(req_dist)
                gpu_dist = gpu_dist / np.sum(gpu_dist)
                
                # 计算KL散度 (请求分布相对于资源分布)
                # 注意：由于请求区域和资源区域数量可能不同，这里简化处理
                # 如果两者数量不同，截取较短的部分计算KL散度
                min_len = min(len(req_dist), len(gpu_dist))
                kl_divergence = entropy(req_dist[:min_len], gpu_dist[:min_len])
            else:
                kl_divergence = 0
            
            # 保存资源分布信息
            resource_dist_info = {
                'time_step': t,
                'total_requested': total_requested,
                'total_gpu_resources': total_gpu_resources,
                'request_to_resource_ratio': request_to_resource_ratio,
                'kl_divergence': kl_divergence,
                'request_distribution': current_requests.tolist(),
                'gpu_distribution': self.gpu_resources.tolist()
            }
            self.results['resource_distribution'].append(resource_dist_info)
            
            # 2. 调用GPU服务器处理组件模拟任务处理
            simulator = self.gpu_server_processor(
                self.gpu_resources,        # GPU资源分布
                self.latency_matrix,       # 延迟矩阵
                allocation_plan,           # 分配矩阵P
                network_jitter_distribution=self.network_jitter_distribution,  # 网络抖动分布
            )

            simulator.current_time_step = t  # 设置当前时间片
            self.allocation_plan = allocation_plan
            # print(f"Allocation plan for time step {t}: {allocation_plan}")
            processing_result = simulator.simulate_parallel_processing()

            # simulator.visualize_results(time_slot=t)
            
            # 保存处理结果
            self.results['processing_results'].append(processing_result)
            
            # 计算当前时间片的指标
            time_step_metrics = {
                'time_step': t,
                'num_tasks': len(processing_result['tasks']),
                'average_completion_time': processing_result.get('average_completion_time', 0),
                'max_completion_time': processing_result.get('max_completion_time', 0),
                'server_utilization': processing_result.get('server_utilization', []).tolist() 
                                    if isinstance(processing_result.get('server_utilization', []), np.ndarray) 
                                    else processing_result.get('server_utilization', []),
                'average_utilization': np.mean(processing_result.get('server_utilization', [0])),
                'total_flops_requested': np.sum(current_requests),
                'total_flops_allocated': np.sum(allocation_plan)
            }

            # 添加到时间片指标列表
            self.results['time_step_metrics'].append(time_step_metrics)
            
            # 收集所有任务数据用于总体统计
            all_tasks.extend(processing_result['tasks'])
            
            # 新增：保存当前时间片的每个任务的详细信息
            for task in processing_result['tasks']:
                task_detail = {
                    'time_step': t,
                    'task_id': task['id'],
                    'inference_time': task['inference_time'],
                    'communication_time': task['communication_time'],
                    'waiting_time': task['waiting_time'],
                    'total_time': task['total_time'],
                    'from_region': task['from_region'],
                    'to_region': task['to_region'],
                    'size': task['size']
                }
                all_task_details.append(task_detail)
        
        # 计算总体评估指标
        self.results['total_tasks'] = len(all_tasks)
        self.results['completed_tasks'] = len(all_tasks)  # 假设所有任务都已完成
        
        if all_tasks:
            self.results['average_completion_time'] = np.mean([task['completion_time'] - task['arrival_time'] 
                                                            for task in all_tasks])
            self.results['max_completion_time'] = np.max([task['completion_time'] - task['arrival_time'] 
                                                        for task in all_tasks])
            self.results['average_waiting_time'] = np.mean([task['waiting_time'] for task in all_tasks])
            
            # 新增：添加其他时间指标的平均值
            self.results['average_inference_time'] = np.mean([task['inference_time'] for task in all_tasks])
            self.results['average_communication_time'] = np.mean([task['communication_time'] for task in all_tasks])
            self.results['average_total_time'] = np.mean([task['total_time'] for task in all_tasks])
        
        # 计算整体GPU利用率
        all_utilizations = [metrics['average_utilization'] for metrics in self.results['time_step_metrics']]
        self.results['average_utilization'] = np.mean(all_utilizations) if all_utilizations else 0
        
        # 记录算法执行时间
        self.results['execution_time'] = time.time() - start_time
        self.results['algorithm_name'] = algorithm_name
        
        print(f"Evaluation completed in {self.results['execution_time']:.2f} seconds")
        print(f"Total tasks: {self.results['total_tasks']}")
        print(f"Average completion time: {self.results['average_completion_time']:.5f}")
        print(f"Average inference time: {self.results['average_inference_time']:.5f}")
        print(f"Average communication time: {self.results['average_communication_time']:.5f}")
        print(f"Average waiting time: {self.results['average_waiting_time']:.2f}")
        print(f"Average GPU utilization: {self.results['average_utilization']:.2f}")
        
        # 新增：将任务详细信息保存为CSV文件
        self._save_detailed_results(algorithm_name, all_task_details)
        
        return self.results

    # 新增：添加保存详细结果的辅助方法
    def _save_detailed_results(self, algorithm_name, all_task_details):
        """
        保存所有任务的详细信息到CSV文件
        
        参数:
            algorithm_name: 算法名称
            all_task_details: 所有任务的详细信息列表
        """
        # 创建结果目录（如果不存在）
        results_dir = "evaluation_results"
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)
        
        # 将任务详情转换为DataFrame
        df_tasks = pd.DataFrame(all_task_details)
        
        # 保存任务详情数据
        task_file = os.path.join(results_dir, f"{algorithm_name}_task_details.csv")
        df_tasks.to_csv(task_file, index=False)
        print(f"Task details saved to {task_file}")
        
        # 保存资源分布信息
        resource_file = os.path.join(results_dir, f"{algorithm_name}_resource_distribution.json")
        with open(resource_file, 'w') as f:
            json.dump(self.results['resource_distribution'], f, indent=2)
        print(f"Resource distribution data saved to {resource_file}")


    def compare_algorithms(self, algorithms_dict, topology_file, num_time_steps=24):
        """
        比较多个算法的性能
        
        参数:
            algorithms_dict: 算法名称和函数的字典 {name: algorithm_function, ...}
            topology_file: 拓扑文件路径
            num_time_steps: 时间片数量
            
        返回:
            比较结果的字典
        """
        comparison_results = {}
        
        # 加载环境
        self.load_environment(topology_file, num_time_steps)
        
        # 针对每个算法运行评估
        for alg_name, alg_func in algorithms_dict.items():
            print(f"\n=== Evaluating algorithm: {alg_name} ===")
            
            # 临时替换分配算法
            original_alg = self.allocation_algorithm
            self.allocation_algorithm = alg_func
            
            # 运行评估
            results = self.run_evaluation(alg_name)
            
            # 保存关键结果
            comparison_results[alg_name] = {
                'average_completion_time': results['average_completion_time'],
                'max_completion_time': results['max_completion_time'],
                'average_waiting_time': results['average_waiting_time'],
                'average_inference_time': results.get('average_inference_time', 0),  # 新增
                'average_communication_time': results.get('average_communication_time', 0),  # 新增
                'average_utilization': results['average_utilization'],
                'execution_time': results['execution_time'],
                'total_tasks': results['total_tasks']
            }
            
            # 恢复原始算法
            self.allocation_algorithm = original_alg
        
        # 新增：保存算法比较结果
        self._save_comparison_results(comparison_results)
        
        return comparison_results

    # 新增：保存算法比较结果
    def _save_comparison_results(self, comparison_results):
        """
        保存算法比较结果到文件
        
        参数:
            comparison_results: 比较结果字典
        """
        # 创建结果目录（如果不存在）
        results_dir = "evaluation_results"
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)
        
        # 保存比较结果
        comparison_file = os.path.join(results_dir, "algorithm_comparison.json")
        with open(comparison_file, 'w') as f:
            json.dump(comparison_results, f, indent=2)
        print(f"Algorithm comparison results saved to {comparison_file}")
        
        # 将结果转换为DataFrame进行可视化
        algorithms = list(comparison_results.keys())
        metrics = list(next(iter(comparison_results.values())).keys())
        
        data = []
        for alg in algorithms:
            row = [alg]
            for metric in metrics:
                row.append(comparison_results[alg][metric])
            data.append(row)
        
        # 保存为CSV
        df = pd.DataFrame(data, columns=['Algorithm'] + metrics)
        csv_file = os.path.join(results_dir, "algorithm_comparison.csv")
        df.to_csv(csv_file, index=False)
        print(f"Algorithm comparison CSV saved to {csv_file}")

    
    def visualize_results(self, save_path=None):
        """
        可视化评估结果
        
        参数:
            save_path: 图表保存路径（如果指定）
            
        返回:
            图表对象的字典
        """
        if not self.results['time_step_metrics']:
            raise ValueError("No results to visualize. Run evaluation first.")
        
        figures = {}
        
        # 1. 每个时间片的完成时间统计
        fig1, ax1 = plt.subplots(figsize=(12, 6))
        
        time_steps = [m['time_step'] for m in self.results['time_step_metrics']]
        avg_times = [m['average_completion_time'] for m in self.results['time_step_metrics']]
        max_times = [m['max_completion_time'] for m in self.results['time_step_metrics']]
        
        ax1.plot(time_steps, avg_times, 'o-', label='Average Completion Time', color='blue')
        ax1.plot(time_steps, max_times, 's-', label='Maximum Completion Time', color='red')
        ax1.set_xlabel('Time Step')
        ax1.set_ylabel('Completion Time')
        ax1.set_title('Task Completion Times by Time Step')
        ax1.legend()
        ax1.grid(True, linestyle='--', alpha=0.7)
        
        figures['completion_times'] = fig1
        
        # 2. 每个时间片的GPU利用率
        fig2, ax2 = plt.subplots(figsize=(12, 6))
        
        avg_utilization = [m['average_utilization'] for m in self.results['time_step_metrics']]
        
        ax2.plot(time_steps, avg_utilization, 'o-', color='green')
        ax2.set_xlabel('Time Step')
        ax2.set_ylabel('Average GPU Utilization')
        ax2.set_title('GPU Utilization by Time Step')
        ax2.set_ylim(0, 1.05)
        ax2.grid(True, linestyle='--', alpha=0.7)
        
        figures['utilization'] = fig2
        
        # 3. 任务数量与资源分配
        fig3, ax3 = plt.subplots(figsize=(12, 6))
        
        num_tasks = [m['num_tasks'] for m in self.results['time_step_metrics']]
        total_requests = [m['total_flops_requested'] for m in self.results['time_step_metrics']]
        total_allocated = [m['total_flops_allocated'] for m in self.results['time_step_metrics']]
        
        ax3.bar(time_steps, num_tasks, alpha=0.7, label='Number of Tasks')
        ax3twin = ax3.twinx()
        ax3twin.plot(time_steps, total_requests, 'o-', color='red', label='Requested FLOPS')
        ax3twin.plot(time_steps, total_allocated, 's-', color='green', label='Allocated FLOPS')
        
        ax3.set_xlabel('Time Step')
        ax3.set_ylabel('Number of Tasks')
        ax3twin.set_ylabel('FLOPS')
        ax3.set_title('Tasks and Resource Allocation by Time Step')
        
        # 合并两个轴的图例
        lines1, labels1 = ax3.get_legend_handles_labels()
        lines2, labels2 = ax3twin.get_legend_handles_labels()
        ax3.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        
        ax3.grid(True, linestyle='--', alpha=0.7)
        
        figures['tasks_and_resources'] = fig3
        
        # 4. 热图：服务器利用率随时间变化
        fig4, ax4 = plt.subplots(figsize=(12, 8))
        
        # 提取每个服务器在每个时间片的利用率
        num_servers = len(self.results['time_step_metrics'][0]['server_utilization'])
        utilization_data = np.zeros((len(time_steps), num_servers))
        
        for i, metrics in enumerate(self.results['time_step_metrics']):
            utilization_data[i, :] = metrics['server_utilization']
        
        im = ax4.imshow(utilization_data.T, aspect='auto', cmap='viridis', interpolation='nearest')
        
        # 添加颜色条
        cbar = plt.colorbar(im, ax=ax4)
        cbar.set_label('Utilization Rate')
        
        # 设置轴标签
        ax4.set_xlabel('Time Step')
        ax4.set_ylabel('Server Index')
        ax4.set_title('Server Utilization Over Time')
        
        # 设置刻度
        ax4.set_xticks(np.arange(len(time_steps)))
        ax4.set_xticklabels(time_steps)
        ax4.set_yticks(np.arange(num_servers))
        ax4.set_yticklabels([f'Server {i}' for i in range(num_servers)])
        
        figures['utilization_heatmap'] = fig4
        
        # 保存图表
        if save_path:
            for name, fig in figures.items():
                fig.savefig(f"{save_path}/{name}.png", dpi=300, bbox_inches='tight')
            print(f"Figures saved to {save_path}")
        
        return figures
    
    def generate_report(self):
        """
        生成评估报告
        
        返回:
            评估报告（字符串）
        """
        if not self.results['time_step_metrics']:
            raise ValueError("No results to report. Run evaluation first.")
        
        algorithm_name = self.results.get('algorithm_name', 'Unknown')
        
        report = f"""
=================================================================
       GPU Resource Allocation Evaluation Report
=================================================================
Algorithm: {algorithm_name}

Overall Metrics:
-----------------------------------------------------------------
Total Tasks Processed:        {self.results['total_tasks']}
Average Completion Time:      {self.results['average_completion_time']:.2f} time units
Maximum Completion Time:      {self.results['max_completion_time']:.2f} time units
Average Waiting Time:         {self.results['average_waiting_time']:.2f} time units
Average GPU Utilization:      {self.results['average_utilization']*100:.2f}%
Algorithm Execution Time:     {self.results['execution_time']:.2f} seconds

Time Step Breakdown:
-----------------------------------------------------------------
"""
        
        # 创建时间片数据表
        time_step_data = []
        for metrics in self.results['time_step_metrics']:
            time_step_data.append({
                'Time Step': metrics['time_step'],
                'Tasks': metrics['num_tasks'],
                'Avg Completion': f"{metrics['average_completion_time']:.2f}",
                'Max Completion': f"{metrics['max_completion_time']:.2f}",
                'GPU Util.': f"{metrics['average_utilization']*100:.2f}%",
                'Requested': f"{metrics['total_flops_requested']:.2f}",
                'Allocated': f"{metrics['total_flops_allocated']:.2f}"
            })
        
        # 转换为DataFrame以获得格式化表格
        df = pd.DataFrame(time_step_data)
        report += df.to_string(index=False)
        
        report += f"""
=================================================================
Server Utilization Summary:
-----------------------------------------------------------------
"""
        
        # 服务器利用率汇总
        server_util_data = []
        num_servers = len(self.results['time_step_metrics'][0]['server_utilization'])
        
        for server_idx in range(num_servers):
            utils = [metrics['server_utilization'][server_idx] for metrics in self.results['time_step_metrics']]
            server_util_data.append({
                'Server': server_idx,
                'Min Util.': f"{min(utils)*100:.2f}%",
                'Avg Util.': f"{np.mean(utils)*100:.2f}%",
                'Max Util.': f"{max(utils)*100:.2f}%"
            })
        
        server_df = pd.DataFrame(server_util_data)
        report += server_df.to_string(index=False)
        
        report += """
=================================================================
"""
        
        return report
    
    def export_results(self, export_path):
        """
        导出评估结果到文件
        
        参数:
            export_path: 导出文件路径
            
        返回:
            None
        """
        if not self.results['time_step_metrics']:
            raise ValueError("No results to export. Run evaluation first.")
        
        import json
        
        # 转换numpy数组为列表以便JSON序列化
        export_data = {k: (v if not isinstance(v, np.ndarray) else v.tolist()) 
                      for k, v in self.results.items() if k not in ['allocation_plans', 'processing_results']}
        
        # 单独处理任务数据
        all_tasks = []
        for step_idx, proc_result in enumerate(self.results['processing_results']):
            for task in proc_result['tasks']:
                task_copy = task.copy()
                task_copy['time_step'] = step_idx
                all_tasks.append(task_copy)
        
        export_data['all_tasks'] = all_tasks
        
        # 导出到JSON文件
        with open(f"{export_path}.json", 'w') as f:
            json.dump(export_data, f, indent=2)
        
        # 导出报告
        with open(f"{export_path}_report.txt", 'w') as f:
            f.write(self.generate_report())
        
        print(f"Results exported to {export_path}.json and {export_path}_report.txt")


    # 新增：CDF绘图辅助函数
    def generate_cdf_plots(self):
        """
        为评估结果生成CDF图表
        """
        import matplotlib.pyplot as plt
        
        # 创建结果目录（如果不存在）
        results_dir = "evaluation_results"
        plots_dir = os.path.join(results_dir, "plots")
        if not os.path.exists(plots_dir):
            os.makedirs(plots_dir)
        
        # 当前算法名称
        algorithm_name = self.results.get('algorithm_name', 'unknown')
        
        # 加载任务详情数据
        task_file = os.path.join(results_dir, f"{algorithm_name}_task_details.csv")
        if not os.path.exists(task_file):
            print(f"Task details file not found at {task_file}")
            return
        
        df = pd.read_csv(task_file)
        
        # 生成CDF图，包含所有时间指标
        plt.figure(figsize=(12, 8))
        
        # 计算并绘制每个指标的CDF
        for metric in ['inference_time', 'communication_time', 'waiting_time', 'total_time']:
            values = sorted(df[metric])
            y = np.arange(1, len(values) + 1) / len(values)
            plt.plot(values, y, label=f'{metric}')
        
        plt.xlabel('Time (seconds)')
        plt.ylabel('CDF')
        plt.title(f'CDF of Time Metrics for {algorithm_name}')
        plt.legend()
        plt.grid(True)
        
        # 保存图表
        cdf_plot_file = os.path.join(plots_dir, f"{algorithm_name}_time_metrics_cdf.png")
        plt.savefig(cdf_plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"CDF plot saved to {cdf_plot_file}")
        
        # 绘制资源分布比例图
        resource_file = os.path.join(results_dir, f"{algorithm_name}_resource_distribution.json")
        if os.path.exists(resource_file):
            with open(resource_file, 'r') as f:
                resource_data = json.load(f)
            
            time_steps = [d['time_step'] for d in resource_data]
            ratios = [d['request_to_resource_ratio'] for d in resource_data]
            kl_divergences = [d['kl_divergence'] for d in resource_data]
            
            # 绘制请求/资源比例图
            plt.figure(figsize=(12, 6))
            plt.plot(time_steps, ratios, marker='o')
            plt.xlabel('Time Step')
            plt.ylabel('Request/Resource Ratio')
            plt.title(f'Request to Resource Ratio for {algorithm_name}')
            plt.grid(True)
            ratio_plot_file = os.path.join(plots_dir, f"{algorithm_name}_request_resource_ratio.png")
            plt.savefig(ratio_plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            # 绘制KL散度图
            plt.figure(figsize=(12, 6))
            plt.plot(time_steps, kl_divergences, marker='o', color='orange')
            plt.xlabel('Time Step')
            plt.ylabel('KL Divergence')
            plt.title(f'KL Divergence between Request and Resource Distributions for {algorithm_name}')
            plt.grid(True)
            kl_plot_file = os.path.join(plots_dir, f"{algorithm_name}_kl_divergence.png")
            plt.savefig(kl_plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"Resource distribution plots saved to {plots_dir}")


# 示例用法
def example_usage():
    """演示如何使用评估器类"""
    
    
    def mock_environment_setup(topology_file, num_time_steps):
        """模拟环境设置组件（仅用于示例）"""
        print(f"Loading environment from {topology_file} for {num_time_steps} time steps")
        
        # 在实际使用中，这里应调用你的现有环境设置组件
        n_regions = 5  # 模拟5个区域
        
        return {
            'gpu_resources': np.array([100, 150, 200, 180, 120]),
            'request_matrix': np.random.rand(n_regions, num_time_steps) * 100,
            'latency_matrix': np.random.rand(n_regions, n_regions) * 50,
            'adjacent_matrix': np.random.randint(0, 2, (n_regions, n_regions)),
            'regions': [f"Region_{i}" for i in range(n_regions)]
        }
    
    def mock_allocation_algorithm(gpu_resources, current_requests, latency_matrix, adjacent_matrix):
        """模拟分配算法组件（仅用于示例）"""
        n_regions = len(current_requests)
        
        # 简单的分配策略，模拟算法输出
        P = np.zeros((n_regions, n_regions))
        for i in range(n_regions):
            for j in range(n_regions):
                if adjacent_matrix[i, j] == 1:
                    P[i, j] = current_requests[i] / n_regions
        
        return P
    
    def mock_gpu_server_processor(gpu_resources, latency_matrix, allocation_plan, time_step=0):
        """模拟GPU服务器处理组件（仅用于示例）"""
        n_regions = len(gpu_resources)
        
        # 生成随机任务和处理结果
        tasks = []
        for i in range(n_regions):
            for j in range(n_regions):
                if allocation_plan[i, j] > 0:
                    task_count = int(allocation_plan[i, j] / 10) + 1
                    for t in range(task_count):
                        tasks.append({
                            'id': len(tasks) + 1,
                            'size': allocation_plan[i, j] / task_count,
                            'from_region': i,
                            'to_region': j,
                            'arrival_time': time_step,
                            'completion_time': time_step + np.random.rand() * 10 + latency_matrix[i, j],
                            'waiting_time': np.random.rand() * 2
                        })
        
        return {
            'tasks': tasks,
            'average_completion_time': np.mean([t['completion_time'] - t['arrival_time'] for t in tasks]) if tasks else 0,
            'max_completion_time': np.max([t['completion_time'] - t['arrival_time'] for t in tasks]) if tasks else 0,
            'server_utilization': np.random.rand(n_regions)
        }
    
    # 创建评估器
    evaluator = GPUResourceAllocationEvaluator(
        environment_setup=mock_environment_setup,
        allocation_algorithm=mock_allocation_algorithm,
        gpu_server_processor=mock_gpu_server_processor
    )
    
    # 加载环境并运行评估
    evaluator.load_environment("example_topology.gml", num_time_steps=10)
    results = evaluator.run_evaluation("Example Algorithm")
    
    # 可视化结果
    figures = evaluator.visualize_results()
    
    # 生成报告
    report = evaluator.generate_report()
    print(report)
    
    # 比较多个算法
    def another_algorithm(gpu_resources, current_requests, latency_matrix, adjacent_matrix):
        """另一个分配算法示例"""
        n_regions = len(current_requests)
        P = np.zeros((n_regions, n_regions))
        for i in range(n_regions):
            P[i, i] = current_requests[i]  # 本地处理所有请求
        return P
    
    algorithms = {
        "Algorithm1": mock_allocation_algorithm,
        "Algorithm2": another_algorithm
    }
    
    comparison = evaluator.compare_algorithms(algorithms, "example_topology.gml", num_time_steps=5)
    print("\nAlgorithm Comparison:")
    for alg, metrics in comparison.items():
        print(f"{alg}: Avg Completion Time = {metrics['average_completion_time']:.2f}, " 
              f"Utilization = {metrics['average_utilization']*100:.2f}%")

if __name__ == "__main__":
    example_usage()