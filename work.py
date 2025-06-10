import GPU_Resource_Simulation 
import GPU_Task_Simulator
from GPU_algorithm_evaluator_v1 import GPUResourceAllocationEvaluator
import numpy as np
import matplotlib.pyplot as plt
from Alogrithm import alg_greedy, alg_roundrobin, alg_duot, alg_standot

# 示例用法
def example_usage():

    def environment_setup(topology_file, num_time_steps):
        """模拟环境设置组件（仅用于示例）"""
        print(f"Loading environment from {topology_file} for {num_time_steps} time steps")
        
        # Create a simulation instance
        sim = GPU_Resource_Simulation.GPUSimulation()

        # Create a custom topology with regions and connections
        sim.load_topology(f'./topo/{topology_file}.gml')  # 加载拓扑文件

        # Allocate GPU resources (in Flops)
        # 自动生成GPU资源和请求分布
        sim.auto_generate_resources_and_distributions(
            base_gpu_resource=100,  # 基本GPU资源量
            base_request_range=(80, 480),  # 请求值范围
            num_request_values=5,  # 每个区域的请求值数量
            spatial_imbalance=10,  # 空间不平衡度
            seed=42  # 随机种子
        )

        # Run the simulation
        results = sim.run_simulation(steps=num_time_steps)

        return results, sim
    
    
    # 创建评估器
    evaluator = GPUResourceAllocationEvaluator(
        environment_setup=environment_setup,
        allocation_algorithm=alg_greedy.greedy_transport_with_queue,
        gpu_server_processor=GPU_Task_Simulator.GPUTaskSimulator
    )
    
    # 加载环境并运行评估
    # evaluator.load_environment("0", num_time_steps=10)
    # results = evaluator.run_evaluation("alg_greedy")
    
    # # 可视化结果
    # figures = evaluator.visualize_results()
    
    # # 生成报告
    # report = evaluator.generate_report()
    # print(report)

    # evaluator.generate_cdf_plots()
    
    algorithms = {
        "greedy": alg_greedy.greedy_transport_with_queue,
        "round_robin": alg_roundrobin.round_robin_transport_with_queue,
        "stand_ot": alg_standot.standard_ot_transport,
        "duot": alg_duot.deep_learning_transport_legal,
    }
    
    comparison = evaluator.compare_algorithms(algorithms, "0", num_time_steps=1)
    print("\nAlgorithm Comparison:")
    for alg, metrics in comparison.items():
        print(f"{alg}: Avg Completion Time = {metrics['average_completion_time']:.5f}, " 
              f"Utilization = {metrics['average_utilization']*100:.2f}%")
    
if __name__ == "__main__":
    example_usage()