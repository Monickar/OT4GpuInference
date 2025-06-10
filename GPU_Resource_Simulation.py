import networkx as nx
from collections import OrderedDict, defaultdict
from typing import Dict, List, Tuple, Any, Optional
from datetime import datetime, timedelta
import random
import numpy as np
import matplotlib.pyplot as plt


class GPUSimulation:
    """
    Simplified simulation environment for modeling GPU resource distribution and inference requests 
    across different geographical regions.
    """
    
    def __init__(self, name: str = "GPUDistributionSimulation"):
        self.name = name
        
        # Network topology
        self.graph = nx.DiGraph()
        
        # Region data
        self.regions = OrderedDict()
        
        # Resource data
        self.gpu_resources = {}  # {region: flops, ...}
        
        # Request data
        self.request_distributions = {}  # {region: [requests_distribution], ...}
        
        # Network data
        self.latency_matrix = np.array([])  # Matrix of latencies between regions

        self.demand_matrix = np.array([])  # Demand matrix for regions

        self.gpu_sources_matrix = np.array([])  # GPU sources matrix for regions

        self.adjacency_matrix = np.array([])  # Adjacency matrix for regions
        
        # Simulation state
        self.current_time = 0
        self.simulation_logs = {
            'requests': [],
            'allocations': [],
            'gpu_utilization': [],
            'latencies': []
        }
        
        # Time series data
        self.time_series = {}
        
    def load_topology(self, topology_file: str):
        """
        Load network topology from a GML file.
        
        Args:
            topology_file: Path to GML file containing network topology
        """
        if not topology_file.endswith('.gml'):
            topology_file += '.gml'
            
        self.graph = nx.read_gml(topology_file)
        
        # Extract name from graph metadata
        try:
            self.name = self.graph.graph.get('name', self.graph.graph.get('Network', 
                    topology_file.replace('.gml', '')))
        except KeyError:
            self.name = topology_file.replace('.gml', '')
        
        # Convert to directed graph if it's not already
        if not nx.is_directed(self.graph):
            self.graph = self.graph.to_directed()
        
        # Extract regions from graph nodes
        for node in self.graph.nodes:
            # Check if the node attributes use lon/lat instead of Latitude/Longitude
            if 'lon' in self.graph.nodes[node] and 'lat' in self.graph.nodes[node]:
                self.regions[node] = {
                    'id': node,
                    'name': self.graph.nodes[node].get('label', str(node)),
                    'longitude': self.graph.nodes[node].get('lon', 0),  # Using lon instead of Longitude
                    'latitude': self.graph.nodes[node].get('lat', 0)    # Using lat instead of Latitude
                }
            else:
                # Fallback to the original format
                self.regions[node] = {
                    'id': node,
                    'name': self.graph.nodes[node].get('label', str(node)),
                    'latitude': self.graph.nodes[node].get('Latitude', 0),
                    'longitude': self.graph.nodes[node].get('Longitude', 0)
                }
        
        # Set up empty latency matrix based on number of regions
        n_regions = len(self.regions)
        self.latency_matrix = np.zeros((n_regions, n_regions))
        
        # Extract latencies from edges if available
        for u, v, data in self.graph.edges(data=True):
            u_idx = list(self.regions.keys()).index(u)
            v_idx = list(self.regions.keys()).index(v)
            
            # Extract latency from edge data, using different possible field names
            if 'latency' in data:
                latency = data['latency']
            elif 'dist' in data:
                # Convert distance to latency (assuming 1ms per distance unit)
                latency = data['dist']
            else:
                # Calculate latency based on geographic distance
                u_lat = self.regions[u]['latitude']
                u_lon = self.regions[u]['longitude']
                v_lat = self.regions[v]['latitude']
                v_lon = self.regions[v]['longitude']
                
                # Use Euclidean distance for 2D coordinate system
                latency = self._calculate_euclidean_distance(u_lon, u_lat, v_lon, v_lat)
            
            self.latency_matrix[u_idx, v_idx] = latency

        # latency 设置为随机矩阵
        self.latency_matrix = np.random.uniform(2, 5, size=(n_regions, n_regions))
        
        print(f"Loaded topology: {self.name} with {len(self.regions)} regions")
        
        return self

    def _calculate_euclidean_distance(self, x1, y1, x2, y2):
        """
        Calculate Euclidean distance between two points in a 2D coordinate system.
        This is more appropriate for the provided GML file where coordinates are in a plane.
        
        Args:
            x1, y1: Coordinates of the first point (longitude, latitude)
            x2, y2: Coordinates of the second point (longitude, latitude)
            
        Returns:
            Euclidean distance between the two points
        """
        return np.sqrt((x2 - x1)**2 + (y2 - y1)**2)

    def _calculate_network_latency(self, from_region, to_region):
        """
        Calculate network latency between two regions based on the latency matrix.
        
        Args:
            from_region: Source region ID
            to_region: Destination region ID
            
        Returns:
            Latency between the two regions
        """
        # Get indices of regions in the latency matrix
        from_idx = list(self.regions.keys()).index(from_region)
        to_idx = list(self.regions.keys()).index(to_region)
        
        return self.latency_matrix[from_idx, to_idx]
        
    def create_custom_topology(self, regions: List[Dict[str, Any]], connections: List[Tuple[str, str, Dict[str, Any]]]):
        """
        Create a custom topology from a list of region definitions and connections.
        
        Args:
            regions: List of region dictionaries with keys: id, name, latitude, longitude
            connections: List of tuples (from_region, to_region, {attributes})
        """
        self.graph = nx.DiGraph()
        self.regions = OrderedDict()
        
        # Add nodes
        for region in regions:
            self.graph.add_node(
                region['id'], 
                label=region.get('name', region['id']),
                Latitude=region.get('latitude', 0),
                Longitude=region.get('longitude', 0)
            )
            
            self.regions[region['id']] = {
                'id': region['id'],
                'name': region.get('name', region['id']),
                'latitude': region.get('latitude', 0),
                'longitude': region.get('longitude', 0)
            }
        
        # Add connections
        for from_region, to_region, attrs in connections:
            # Calculate latency based on distance if not provided
            if 'latency' not in attrs:
                from_lat = self.regions[from_region]['latitude']
                from_lon = self.regions[from_region]['longitude']
                to_lat = self.regions[to_region]['latitude']
                to_lon = self.regions[to_region]['longitude']
                
                attrs['latency'] = self._calculate_distance(from_lat, from_lon, to_lat, to_lon)
            
            self.graph.add_edge(
                from_region, 
                to_region, 
                latency=attrs['latency']
            )
            
            # Also add reverse edge if not already specified
            if not self.graph.has_edge(to_region, from_region):
                self.graph.add_edge(
                    to_region,
                    from_region,
                    latency=attrs['latency']
                )
        
        # Update latency matrix
        n_regions = len(self.regions)
        self.latency_matrix = np.zeros((n_regions, n_regions))
        
        for u, v, data in self.graph.edges(data=True):
            u_idx = list(self.regions.keys()).index(u)
            v_idx = list(self.regions.keys()).index(v)
            
            self.latency_matrix[u_idx, v_idx] = data['latency']
        
        return self
    
    def allocate_gpus(self, allocations: Dict[str, float]):
        """
        Allocate GPU resources to regions.
        
        Args:
            allocations: Dictionary of {region_id: flops, ...} where flops represents 
                        the computational capacity of GPUs in the region
        """
        self.gpu_resources = allocations
        
        # Ensure all regions mentioned in allocations exist in the graph
        for region_id in allocations:
            if region_id not in self.regions:
                raise ValueError(f"Region {region_id} not found in topology")
        
        return self
    
    def set_request_distributions(self, distributions: Dict[str, List[float]]):
        """
        Set request distributions for regions.
        
        Args:
            distributions: Dictionary of {region_id: [request_distribution], ...}
                          where request_distribution is a list of possible request values
                          that can be randomly selected for each task in a time step
        """
        self.request_distributions = distributions
        
        # Ensure all regions mentioned in distributions exist in the graph
        for region_id in distributions:
            if region_id not in self.regions:
                raise ValueError(f"Region {region_id} not found in topology")
        
        return self
    
    def generate_random_requests(self, time_step=None):
        """
        Generate random requests for each region based on their distribution.
        
        Args:
            time_step: Optional time step to use for seeding random generation
            
        Returns:
            Dictionary of {region_id: [task1, task2, ...], ...} where each task
            is a randomly selected value from the region's distribution
        """
        # Set random seed if time_step is provided for reproducibility
        if time_step is not None:
            random.seed(time_step)
            
        requests = {}
        total_gpu_resources = sum(self.gpu_resources.values())
        
        # First pass: generate random number of tasks for each region
        for region_id, distribution in self.request_distributions.items():
            # Randomly determine number of tasks (between 1 and max 5)
            num_tasks = random.randint(1, 5)
            
            # Generate random request values for each task
            region_tasks = [random.choice(distribution) for _ in range(num_tasks)]
            
            requests[region_id] = region_tasks
        
        # Check if total requests exceed total resources
        # total_requests = sum(sum(tasks) for tasks in requests.values())
        # if total_requests > total_gpu_resources:
        #     # Scale all requests to fit within total resources
        #     scaling_factor = total_gpu_resources / total_requests
        #     for region_id in requests:
        #         requests[region_id] = [task * scaling_factor for task in requests[region_id]]
            
        return requests
    
    def run_simulation(self, steps: int = 24):
        """
        Run simulation for a specified number of steps, generating random requests
        for each time step.
        
        Args:
            steps: Number of time steps to simulate
            
        Returns:
            Dictionary containing GPU resources and requests for each time step
        """
        # Reset logs
        simulation_results = {
            'gpu_resources': self.gpu_resources,  # Fixed GPU resources
            'requests_by_step': []  # Will contain requests for each time step
        }
        
        # Validate that we have all necessary data
        if not self.regions:
            raise ValueError("No regions defined. Load or create a topology first.")
        
        if not self.gpu_resources:
            raise ValueError("No GPU resources allocated. Use allocate_gpus() first.")
        
        if not self.request_distributions:
            raise ValueError("No request distributions defined. Use set_request_distributions() first.")
        
        # Calculate total GPU resources
        total_gpu_resources = sum(self.gpu_resources.values())
        
        print(f"Starting simulation with {len(self.regions)} regions and {total_gpu_resources} total GPU resources")
        
        # Run simulation for each time step
        for step in range(steps):
            # Generate random requests for this time step
            step_requests = self.generate_random_requests(time_step=step)
            
            # Add requests to results
            simulation_results['requests_by_step'].append(step_requests)
            
            # Calculate statistics for logging
            total_tasks = sum(len(tasks) for tasks in step_requests.values())
            total_flops = sum(sum(tasks) for tasks in step_requests.values())
            
            print(f"Step {step}: Generated {total_tasks} tasks requiring {total_flops:.2f} FLOPs")

        self.simulation_logs = simulation_results

        self.generate_demand_and_latency()
        
        return simulation_results

    def visualize_region_demands(self, simulation_results):
        """
        Visualize the total demand for each region across all time steps.
        
        Args:
            simulation_results: Results from run_simulation() method
            
        Returns:
            matplotlib figure object
        """
        if 'requests_by_step' not in simulation_results:
            raise ValueError("Invalid simulation results. Run simulation first.")
        
        # Extract data
        steps = len(simulation_results['requests_by_step'])
        regions = list(self.regions.keys())
        
        # Calculate total demand per region per time step
        region_demands = {region: [] for region in regions}
        sum_demans = []
        
        for step_idx, step_requests in enumerate(simulation_results['requests_by_step']):
            slot_sum = 0
            for region in regions:
                if region in step_requests:
                    # Sum all tasks for this region in this time step
                    total_demand = sum(step_requests[region])
                else:
                    total_demand = 0
                
                region_demands[region].append(total_demand)
                slot_sum += total_demand
            
            sum_demans.append(slot_sum)

        # Create visualization
        plt.figure(figsize=(12, 6))
        
        # Plot demand line for each region
        for region, demands in region_demands.items():
            plt.plot(range(steps), demands, marker='o', label=f"Region {region}")

        plt.plot(range(steps), sum_demans, marker='o', label=f"Total")
        
        plt.title("Total GPU Demand by Region Across Time Steps")
        plt.xlabel("Time Step")
        plt.ylabel("Total GPU Demand (FLOPS)")
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend()
        plt.tight_layout()
        
        # Return figure for potential saving or further modification
        return plt.gcf()
    
    def generate_demand_and_latency(self):
        """
        Generate demand matrix and latency matrix.
        
        The demand matrix has regions as rows and time steps as columns,
        showing the total demand for each region at each time step.
        
        The latency matrix shows the latency between each pair of regions.
        Calculate latency between all pairs of nodes in the topology.
        For directly connected nodes, use the edge latency.
        For nodes not directly connected, find the shortest path and sum the latencies.
        
        Returns:
            

        Returns:
            Tuple containing:
            - demand_matrix: NumPy array of shape (num_regions, num_time_steps)
            - numpy.ndarray: Matrix of latencies between all pairs of nodes)
        """

        
        regions = list(self.regions.keys())
        num_regions = len(regions)
        
        # If simulation_results was passed directly from run_simulation
        if hasattr(self, 'simulation_logs') and 'requests_by_step' in self.simulation_logs:
            time_steps = len(self.simulation_logs['requests_by_step'])
            requests_data = self.simulation_logs['requests_by_step']
        else:
            # Try to access old format simulation logs
            time_steps = len(self.simulation_logs['requests'])
            requests_data = self.simulation_logs['requests']
        
        # Initialize demand matrix
        # Initialize demand matrix
        print("time_steps", time_steps)
        demand_matrix = np.zeros((num_regions, time_steps))

        # Fill demand matrix
        for t in range(time_steps):
            step_requests = requests_data[t]
            
            for i, region in enumerate(regions):
                if region in step_requests:
                    # If requests are lists of tasks (new format)
                    if isinstance(step_requests[region], list):
                        demand_matrix[i, t] = int(sum(step_requests[region]))
                    else:
                        # Old format (single value)
                        demand_matrix[i, t] = int(step_requests[region])

                    

        regions = list(self.regions.keys())
        n_regions = len(regions)
        
        # Initialize latency matrix with infinity
        latency_matrix = np.full((n_regions, n_regions), np.inf)
        
        # Set diagonal to zero (latency to self is zero)
        np.fill_diagonal(latency_matrix, 0)

        self.adjacency_matrix = np.zeros((n_regions, n_regions))
        
        # Fill in direct connections from graph
        for u, v, data in self.graph.edges(data=True):
            u_idx = regions.index(u)
            v_idx = regions.index(v)
            latency = data.get('latency', self._calculate_euclidean_distance(
                self.regions[u]['latitude'], self.regions[u]['longitude'],
                self.regions[v]['latitude'], self.regions[v]['longitude']
            ))
            latency_matrix[u_idx, v_idx] = latency
            self.adjacency_matrix[u_idx, v_idx] = 1  # Mark as connected
            self.adjacency_matrix[v_idx, u_idx] = 1  # Mark as connected in both directions
        
        # Find shortest paths using Floyd-Warshall algorithm
        for k in range(n_regions):
            for i in range(n_regions):
                for j in range(n_regions):
                    if latency_matrix[i, k] + latency_matrix[k, j] < latency_matrix[i, j]:
                        latency_matrix[i, j] = latency_matrix[i, k] + latency_matrix[k, j]
        
        # Create a dictionary mapping indices to region IDs for reference
        idx_to_region = {idx: region for idx, region in enumerate(regions)}
        
        # Print summary
        print(f"Calculated all-pairs latency matrix ({n_regions}x{n_regions})")
        print("Sample latencies:")
        for i in range(min(3, n_regions)):
            for j in range(min(3, n_regions)):
                if i != j:
                    print(f"  {idx_to_region[i]} → {idx_to_region[j]}: {latency_matrix[i, j]:.2f}ms")

        self.demand_matrix = demand_matrix


        # latency 对角线元素增加 2~5 随机数
        # latency_matrix += np.random.uniform(2, 5, size=(n_regions, n_regions))
        # latency 设置为全为1
        latency_matrix = np.ones((n_regions, n_regions))

        # 对 latency 进行重新设置，对于gpu资源高的点，latency的值越低
        for i in range(n_regions):
            for j in range(n_regions):
                if i != j:
                    # 计算latency与gpu资源的关系
                    latency_matrix[i, j] = latency_matrix[i, j] * (self.gpu_resources[regions[i]] / max(self.gpu_resources.values()))

        self.latency_matrix = latency_matrix

        # set gpu_sources_matrix
        gpu_sources_matrix = np.zeros((1, n_regions))
        for i in range(n_regions):
            gpu_sources_matrix[0, i] = self.gpu_resources[regions[i]]

        self.gpu_sources_matrix = gpu_sources_matrix

        return demand_matrix, latency_matrix


    def auto_generate_resources_and_distributions(self, base_gpu_resource=100, base_request_range=(10, 100), 
                                                num_request_values=4, spatial_imbalance=0.0, seed=42):
        """
        Automatically generate GPU resources and request distributions based on topology.
        
        GPU resources are allocated based on node centrality (more central nodes get more resources).
        Request distributions are generated with values that scale based on node degree
        (more connected nodes may have higher request potential).
        
        Args:
            base_gpu_resource: Base GPU resource value to scale from (default: 100 FLOPS)
            base_request_range: Tuple of (min, max) request values (default: (10, 100))
            num_request_values: Number of values to generate for each region's distribution (default: 4)
            spatial_imbalance: Controls the spatial imbalance between resources and demand (default: 0.0)
                            Values 0.0: Balanced (resources and demands follow same distribution)
                            Values 1.0: Completely imbalanced (regions with high resources have low demand and vice versa)
                            Values between 0-1: Partial imbalance
            seed: Random seed for reproducibility (default: 42)
            
        Returns:
            self: For method chaining
        """
        if not self.regions:
            raise ValueError("No regions defined. Load or create a topology first.")
        
        # Set random seed if provided
        # if seed is not None:
        random.seed(42)
        np.random.seed(42)
        
        # Calculate node centrality to determine resource allocation
        # More central nodes get more GPU resources
        centrality = nx.betweenness_centrality(self.graph)
        
        # Calculate node degrees for request scaling
        node_degrees = dict(self.graph.degree())
        
        # Find min/max centrality and degree for scaling
        min_centrality = min(centrality.values()) if centrality else 0
        max_centrality = max(centrality.values()) if centrality else 1
        centrality_range = max_centrality - min_centrality if max_centrality > min_centrality else 1
        
        min_degree = min(node_degrees.values()) if node_degrees else 0
        max_degree = max(node_degrees.values()) if node_degrees else 1
        degree_range = max_degree - min_degree if max_degree > min_degree else 1
        
        # Generate GPU resources based on centrality
        gpu_resources = {}
        region_centrality_scores = {}  # Store for later use in demand generation
        
        for region_id in self.regions:
            # Scale GPU resources based on centrality (more central regions get more resources)
            # Add random variation (0.8-1.2) to make it less deterministic
            central_factor = (centrality.get(region_id, min_centrality) - min_centrality) / centrality_range
            region_centrality_scores[region_id] = central_factor  # Store for demand calculation
            
            random_factor = 0.8 + 0.4 * random.random()  # Random factor between 0.8 and 1.2
            
            # Compute resource amount (at least base_gpu_resource)
            resource_amount = max(
                base_gpu_resource,
                base_gpu_resource * (1 + central_factor) * random_factor
            )
            
            gpu_resources[region_id] = round(resource_amount, 1)  # Round to 1 decimal place
        
        # Generate request distributions - now with spatial imbalance factor
        request_distributions = {}


        np.random.seed(seed)
        random.seed(seed)
        for region_id in self.regions:
            # Get base factor from node degree
            degree_factor = (node_degrees.get(region_id, min_degree) - min_degree) / degree_range
            
            # Apply spatial imbalance - invert the centrality score based on imbalance parameter
            # When spatial_imbalance = 0: demand_factor = degree_factor (normal behavior)
            # When spatial_imbalance = 1: demand_factor is inverse of centrality (high resources = low demand)
            centrality_score = region_centrality_scores[region_id]
            inverse_centrality = 1 - centrality_score
            
            # Blend between normal degree-based factor and inverse centrality based on spatial_imbalance
            demand_factor = degree_factor * (1 - spatial_imbalance) + inverse_centrality * spatial_imbalance
            
            # Calculate min/max request values for this region
            min_request = base_request_range[0]
            max_request = min_request + (base_request_range[1] - min_request) * (0.5 + 0.5 * demand_factor)
            
            # Generate random distribution values
            distribution = []
            for _ in range(num_request_values):
                # Generate random value with some clustering for realism
                if random.random() < 0.7:  # 70% chance of clustering
                    # Cluster around certain values
                    cluster_points = [
                        min_request + (max_request - min_request) * 0.25,
                        min_request + (max_request - min_request) * 0.5,
                        min_request + (max_request - min_request) * 0.75
                    ]
                    base_value = random.choice(cluster_points)
                    variation = (max_request - min_request) * 0.1  # 10% variation
                    value = base_value + random.uniform(-variation, variation)
                else:
                    # Completely random within range
                    value = random.uniform(min_request, max_request)
                
                # Ensure within bounds and round
                value = max(min_request, min(max_request, value))
                distribution.append(round(value, 1))  # Round to 1 decimal place
            
            request_distributions[region_id] = distribution
        
        # Apply the generated values
        self.allocate_gpus(gpu_resources)
        self.set_request_distributions(request_distributions)
        
        # Print summary
        print(f"Auto-generated GPU resources and request distributions for {len(self.regions)} regions")
        print(f"Spatial imbalance factor: {spatial_imbalance} (0=balanced, 1=completely imbalanced)")
        
        # Calculate correlation between resources and average demands to show imbalance
        resources_list = []
        avg_demands_list = []
        
        print("\nRegion  |  GPU Resources  |  Avg Request  |  Resource-Demand Ratio")
        print("--------------------------------------------------------------")
        
        for region_id in sorted(self.regions):
            resource = gpu_resources[region_id]
            avg_demand = sum(request_distributions[region_id]) / len(request_distributions[region_id])
            ratio = resource / avg_demand if avg_demand > 0 else float('inf')
            
            resources_list.append(resource)
            avg_demands_list.append(avg_demand)
            
            print(f"{region_id:6} | {resource:14.1f} | {avg_demand:12.1f} | {ratio:8.2f}")
        
        # Calculate correlation coefficient between resources and demands
        if len(resources_list) > 1:  # Need at least 2 points for correlation
            correlation = np.corrcoef(resources_list, avg_demands_list)[0, 1]
            print(f"\nCorrelation between resources and demands: {correlation:.2f}")
            print(f"(Negative values indicate greater spatial imbalance)")
        
        # Validate total requests don't exceed total resources
        total_gpu = sum(gpu_resources.values())
        max_possible_request = sum(max(dist) for dist in request_distributions.values())
        avg_possible_request = sum(sum(dist)/len(dist) for dist in request_distributions.values())
        
        print(f"\nTotal GPU resources: {total_gpu} FLOPS")
        print(f"Maximum possible requests (worst case): {max_possible_request} FLOPS")
        print(f"Average possible requests: {avg_possible_request} FLOPS")
        print(f"Resource-demand ratio (average case): {total_gpu/avg_possible_request:.2f}")
        
        if max_possible_request > total_gpu:
            print("WARNING: Maximum possible requests exceed total GPU resources.")
            print("         This is not necessarily a problem as it's unlikely all regions")
            print("         will have their maximum requests simultaneously.")
        
        return self