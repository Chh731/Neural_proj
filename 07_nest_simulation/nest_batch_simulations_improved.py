#!/usr/bin/env python3
"""
Script to run batch simulations for multiple networks using YAML parameter files.
This version includes improved scaling mechanisms for more realistic firing rates.
"""

import os
import sys
import yaml
import subprocess
import time
import numpy as np

def get_yaml_files(directory='yaml'):
    """Get all network parameter YAML files in the directory."""
    yaml_files = []
    for file in os.listdir(directory):
        if file.endswith('_network_params.yaml'):
            yaml_files.append(os.path.join(directory, file))
    return yaml_files

def run_simulation(yaml_file, scale_factor=1.0, short_simulation=False, improved_scaling=False):
    """Run a single simulation using the nest_yaml_simulation.py script."""
    network_id = os.path.basename(yaml_file).replace('_network_params.yaml', '')
    print(f"Running simulation for {network_id}...")
    
    # Create storage directories if they don't exist
    storage_dir = "storage"
    pkl_dir = os.path.join(storage_dir, "pkl_files")
    
    os.makedirs(storage_dir, exist_ok=True)
    os.makedirs(pkl_dir, exist_ok=True)
    
    # Create output file name in the pkl_files directory with consistent naming
    output_file = os.path.join(pkl_dir, f"{network_id}_spiketimes.pkl")
    
    try:
        # Prepare command arguments
        sim_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nest_yaml_simulation.py')
        cmd = [sys.executable, sim_script, yaml_file]
        
        # Add output file (place it before other optional arguments)
        cmd.append(output_file)
        
        # Add scale factor if not 1.0
        if scale_factor != 1.0:
            cmd.extend(['--scale-factor', str(scale_factor)])
            
        # Add short simulation flag if requested
        if short_simulation:
            cmd.append('--short')
            
        # Add improved scaling flag if requested
        if improved_scaling:
            cmd.append('--improved-scaling')
            
        # Run the simulation script
        start_time = time.time()
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)  # 10 minute timeout
        
        end_time = time.time()
        
        if result.returncode == 0:
            # Print stdout for debugging
            if result.stdout:
                print(result.stdout)
                
            # Check if both spiketimes and results files were created
            spiketimes_exists = os.path.exists(output_file)
            
            # Derive results file name from output_file
            if output_file.endswith("_spiketimes.pkl"):
                results_file = output_file.replace("_spiketimes.pkl", "_results.pkl")
            else:
                # Construct results file name following the same pattern
                dir_name = os.path.dirname(output_file)
                base_name = os.path.basename(output_file)
                if base_name.endswith(".pkl"):
                    base_name = base_name[:-4]  # Remove .pkl extension
                results_file = os.path.join(dir_name, f"{base_name}_results.pkl")
                
            results_exists = os.path.exists(results_file)
            
            
            if spiketimes_exists and results_exists:
                print(f"Simulation for {network_id} completed successfully in {end_time - start_time:.2f} seconds")
                return True
            elif not spiketimes_exists and results_exists:
                print(f"Simulation for {network_id} generated results but spiketimes file was not created")
                if result.stderr:
                    print("STDERR:")
                    print(result.stderr)
                return False
            elif spiketimes_exists and not results_exists:
                print(f"Simulation for {network_id} generated spiketimes but results file was not created")
                if result.stderr:
                    print("STDERR:")
                    print(result.stderr)
                return False
            else:
                print(f"Simulation for {network_id} completed but no output files were created")
                if result.stderr:
                    print("STDERR:")
                    print(result.stderr)
                return False
        else:
            print(f"Simulation for {network_id} failed with return code {result.returncode}")
            if result.stderr:
                print("STDERR:")
                print(result.stderr)
            return False
    except subprocess.TimeoutExpired:
        print(f"Simulation for {network_id} timed out")
        return False
    except Exception as e:
        print(f"Error running simulation for {network_id}: {e}")
        return False

def get_network_info(yaml_file):
    """Get information about a network from its YAML file."""
    try:
        with open(yaml_file, 'r') as f:
            content = f.read()
            # Handle YAML files that might not have proper document start markers
            try:
                params = yaml.safe_load(content)
            except yaml.YAMLError as e:
                print(f"YAML parsing error in {yaml_file}: {e}")
                # Try to manually parse some key fields when YAML parsing fails
                params = {}
                lines = content.split('\n')
                for line in lines:
                    line = line.strip()
                    if line.startswith('network_id:'):
                        params['network_id'] = line.split(':', 1)[1].strip().strip('"\'')
                    elif line.startswith('N:'):
                        # Try to parse the N array from the following lines
                        try:
                            # Find the next lines with the array values
                            n_values = []
                            # Look for lines that start with dash after N:
                            for next_line in lines[lines.index(line)+1:]:
                                next_line = next_line.strip()
                                if next_line.startswith('- '):
                                    n_values.append(int(next_line[2:]))
                                elif next_line and not next_line.startswith('-') and ':' in next_line:
                                    # Break if we encounter a new key
                                    break
                            if len(n_values) >= 2:
                                params['N'] = n_values
                        except:
                            params['N'] = [0, 0]
                    elif line.startswith('p:') and 'p' not in params:
                        try:
                            params['p'] = float(line.split(':', 1)[1].strip())
                        except:
                            params['p'] = 0.0
            
            # Get network information
            network_id = params.get('network_id', os.path.basename(yaml_file).replace('_network_params.yaml', ''))
            if 'N' in params and len(params['N']) >= 2:
                N_E = params['N'][0]  # Excitatory neurons
                N_I = params['N'][1]  # Inhibitory neurons
            else:
                N_E, N_I = 0, 0
            p = params.get('p', 0.0)  # Connection probability
            return network_id, N_E + N_I, p
    except Exception as e:
        print(f"Error reading network info for {yaml_file}: {e}")
        base_name = os.path.basename(yaml_file).replace('_network_params.yaml', '')
        return base_name, 0, 0.0

def categorize_network(network_size, conn_prob):
    """
    Categorize networks based on required scaling factors.
    Takes into account both network size and connection probability to estimate total connections.
    
    Returns:
        tuple: (category, scale_factor, short_simulation)
    """
    # Calculate total connections estimate
    # Total connections = N^2 * p (approximate formula for random networks)
    total_connections = (network_size * network_size) * conn_prob
    
    # Define network categories based on total connections
    if total_connections <= 1e6:  # 1 million connections or less
        # Small networks that can run at full scale
        return "small", 1.0, False
    elif total_connections <= 1e7:  # Up to 10 million connections
        # Medium networks that can run at full scale
        return "medium", 1.0, False
    elif total_connections <= 1e8:  # Up to 100 million connections
        # Large networks that can run at full scale
        return "large", 1.0, False
    elif total_connections <= 1e9:  # Up to 1 billion connections
        # Networks that require moderate scaling (10x smaller - connections reduced 100x)
        scale_factor = max(0.1, min(1.0, 10000.0 / network_size))
        return "very_large", scale_factor, True
    else:  # More than 1 billion connections
        # Networks that require significant scaling (100x smaller - connections reduced 10000x)
        scale_factor = max(0.005, min(1.0, 5000.0 / network_size))
        return "extremely_large", scale_factor, True

def analyze_scaling_requirements():
    """Analyze the scaling requirements for all networks and categorize them."""
    print("Analyzing scaling requirements for all networks...")
    yaml_files = get_yaml_files()
    
    if not yaml_files:
        print("No YAML network parameter files found in the yaml directory")
        return
    
    # Collect network information
    network_info = []
    for yaml_file in yaml_files:
        network_id, network_size, conn_prob = get_network_info(yaml_file)
        network_info.append((yaml_file, network_id, network_size, conn_prob))
    
    # Sort by network size
    network_info.sort(key=lambda x: x[2])
    
    print(f"Found {len(network_info)} network parameter files:")
    print(f"{'Network ID':<20} {'Size':<10} {'Conn Prob':<12} {'Total Conns':<15} {'Category':<20} {'Scale Factor':<15} {'Short Sim':<10}")
    print("-" * 95)
    
    for yaml_file, network_id, network_size, conn_prob in network_info:
        total_connections = (network_size * network_size) * conn_prob
        category, scale_factor, short_simulation = categorize_network(network_size, conn_prob)
        print(f"{network_id:<20} {network_size:<10} {conn_prob:<12.4f} {total_connections:<15.0f} {category:<20} {scale_factor:<15.6f} {str(short_simulation):<10}")
    
    # Show system limitations analysis
    print("\nSystem Limitations Analysis:")
    print("=" * 50)
    print("Network Categories:")
    print("  small              : Networks with ≤1M connections (no scaling)")
    print("  medium             : Networks with ≤10M connections (no scaling)")
    print("  large              : Networks with ≤100M connections (no scaling)")
    print("  very_large         : Networks with ≤1B connections (10x smaller)")
    print("  extremely_large    : Networks with >1B connections (100x smaller)")
    print("\nScaling Factors:")
    print("  Scale factor of 1.0: No scaling required")
    print("  Scale factor of 0.1: Network reduced to 10x smaller (connections reduced 100x)")
    print("  Scale factor of 0.01: Network reduced to 100x smaller (connections reduced 10000x)")
    print("\nNote: Total connections estimated as N² × p where N is network size and p is connection probability")

def main():
    """Main function to run batch simulations."""
    print("Finding YAML network parameter files...")
    yaml_files = get_yaml_files()
    
    if not yaml_files:
        print("No YAML network parameter files found in the yaml directory")
        return
    
    # Collect network information
    network_info = []
    for yaml_file in yaml_files:
        network_id, network_size, conn_prob = get_network_info(yaml_file)
        network_info.append((yaml_file, network_id, network_size, conn_prob))
    
    # Sort by network size
    network_info.sort(key=lambda x: x[2])
    
    print(f"Found {len(network_info)} network parameter files:")
    for yaml_file, network_id, network_size, conn_prob in network_info:
        print(f"  - {network_id} ({network_size} neurons, p={conn_prob:.4f})")
    
    # Run simulations with different scaling based on network size and connection probability
    successful_simulations = []
    failed_simulations = []
    
    for yaml_file, network_id, network_size, conn_prob in network_info:
        print(f"\n{'='*50}")
        print(f"Processing {network_id} ({network_size} neurons, p={conn_prob:.4f})")
        print(f"{'='*50}")
        
        # Calculate a combined scaling factor based on both network size and connection probability
        # This maintains approximately constant connectivity (in-degree) as we scale
        combined_factor = network_size * conn_prob
        
        # Calculate total connections for more accurate scaling
        total_connections = (network_size * network_size) * conn_prob
        
        if network_size > 200000 or conn_prob > 0.95 or total_connections > 1e10:  # Extremely large network
            # For extremely large networks, we scale down more aggressively
            # Using combined factor: target ~5000 neurons with similar connectivity
            scale_factor = max(0.001, min(1.0, 5000.0 / network_size))
            short_simulation = True
            print(f"Extremely large network detected (size: {network_size}, conn_prob: {conn_prob:.4f})")
            print(f"Using scale factor {scale_factor} and short simulation to maintain constant connectivity")
        elif network_size > 100000 or conn_prob > 0.9 or total_connections > 1e9:  # Very large network
            # For very large networks, we scale down significantly
            # Using combined factor: target ~10000 neurons with similar connectivity
            scale_factor = max(0.002, min(1.0, 10000.0 / network_size))
            short_simulation = True
            print(f"Very large network detected (size: {network_size}, conn_prob: {conn_prob:.4f})")
            print(f"Using scale factor {scale_factor} and short simulation to maintain constant connectivity")
        elif network_size > 50000 or total_connections > 1e8:  # Large network
            # For large networks, moderate scaling
            # Using combined factor: target ~20000 neurons with similar connectivity
            scale_factor = max(0.005, min(1.0, 20000.0 / network_size))
            short_simulation = True
            print(f"Large network detected (size: {network_size}, conn_prob: {conn_prob:.4f})")
            print(f"Using scale factor {scale_factor} and short simulation to maintain constant connectivity")
        elif network_size > 10000:  # Medium network
            # For medium networks, light scaling
            # Using combined factor: target ~50000 neurons with similar connectivity
            scale_factor = max(0.05, min(1.0, 50000.0 / network_size))
            short_simulation = False
            print(f"Medium network detected (size: {network_size}, conn_prob: {conn_prob:.4f})")
            print(f"Using scale factor {scale_factor} to maintain constant connectivity")
        else:  # Small network
            # For small networks, minimal or no scaling
            scale_factor = 0.1 if network_size > 5000 else 1.0
            short_simulation = False
            print(f"Small network detected (size: {network_size}, conn_prob: {conn_prob:.4f})")
            print(f"Using scale factor {scale_factor}")
        
        # For large networks, use improved scaling to get more realistic firing rates
        improved_scaling = network_size > 50000
        
        if run_simulation(yaml_file, scale_factor, short_simulation, improved_scaling):
            successful_simulations.append(network_id)
        else:
            failed_simulations.append(network_id)
    
    # Print summary
    print(f"\n{'='*50}")
    print("SIMULATION BATCH COMPLETE")
    print(f"{'='*50}")
    print(f"Successful simulations: {len(successful_simulations)}")
    for network_id in successful_simulations:
        print(f"  - {network_id}")
    
    if failed_simulations:
        print(f"Failed simulations: {len(failed_simulations)}")
        for network_id in failed_simulations:
            print(f"  - {network_id}")

def run_all_full_scale():
    """Run all simulations at full scale (may take a long time for large networks)."""
    print("Finding YAML network parameter files...")
    yaml_files = get_yaml_files()
    
    if not yaml_files:
        print("No YAML network parameter files found in the yaml directory")
        return
    
    # Collect network information
    network_info = []
    for yaml_file in yaml_files:
        network_id, network_size, conn_prob = get_network_info(yaml_file)
        network_info.append((yaml_file, network_id, network_size, conn_prob))
    
    # Sort by network size
    network_info.sort(key=lambda x: x[2])
    
    print(f"Found {len(network_info)} network parameter files:")
    for yaml_file, network_id, network_size, conn_prob in network_info:
        print(f"  - {network_id} ({network_size} neurons, p={conn_prob:.4f})")
    
    # Run simulations at full scale
    successful_simulations = []
    failed_simulations = []
    
    for yaml_file, network_id, network_size, conn_prob in network_info:
        print(f"\n{'='*50}")
        print(f"Processing {network_id} at full scale")
        print(f"{'='*50}")
        
        if run_simulation(yaml_file, scale_factor=1.0, short_simulation=False):
            successful_simulations.append(network_id)
        else:
            failed_simulations.append(network_id)
    
    # Print summary
    print(f"\n{'='*50}")
    print("FULL SCALE SIMULATION BATCH COMPLETE")
    print(f"{'='*50}")
    print(f"Successful simulations: {len(successful_simulations)}")
    for network_id in successful_simulations:
        print(f"  - {network_id}")
    
    if failed_simulations:
        print(f"Failed simulations: {len(failed_simulations)}")
        for network_id in failed_simulations:
            print(f"  - {network_id}")

def run_improved_scaling():
    """Run all simulations with improved scaling for more realistic firing rates."""
    print("Finding YAML network parameter files...")
    yaml_files = get_yaml_files()
    
    if not yaml_files:
        print("No YAML network parameter files found in the yaml directory")
        return
    
    # Collect network information
    network_info = []
    for yaml_file in yaml_files:
        network_id, network_size, conn_prob = get_network_info(yaml_file)
        network_info.append((yaml_file, network_id, network_size, conn_prob))
    
    # Sort by network size
    network_info.sort(key=lambda x: x[2])
    
    print(f"Found {len(network_info)} network parameter files:")
    for yaml_file, network_id, network_size, conn_prob in network_info:
        print(f"  - {network_id} ({network_size} neurons, p={conn_prob:.4f})")
    
    # Run simulations with improved scaling
    successful_simulations = []
    failed_simulations = []
    
    for yaml_file, network_id, network_size, conn_prob in network_info:
        print(f"\n{'='*50}")
        print(f"Processing {network_id} with improved scaling ({network_size} neurons, p={conn_prob:.4f})")
        print(f"{'='*50}")
        
        # Calculate total connections for more accurate scaling
        total_connections = (network_size * network_size) * conn_prob
        
        if network_size > 200000 or conn_prob > 0.95 or total_connections > 1e10:  # Extremely large network
            # For extremely large networks, we scale down more aggressively
            scale_factor = max(0.001, min(1.0, 5000.0 / network_size))
            short_simulation = True
            print(f"Extremely large network detected (size: {network_size}, conn_prob: {conn_prob:.4f})")
            print(f"Using scale factor {scale_factor} and short simulation with improved scaling")
        elif network_size > 100000 or conn_prob > 0.9 or total_connections > 1e9:  # Very large network
            # For very large networks, we scale down significantly
            scale_factor = max(0.002, min(1.0, 10000.0 / network_size))
            short_simulation = True
            print(f"Very large network detected (size: {network_size}, conn_prob: {conn_prob:.4f})")
            print(f"Using scale factor {scale_factor} and short simulation with improved scaling")
        elif network_size > 50000 or total_connections > 1e8:  # Large network
            # For large networks, moderate scaling
            scale_factor = max(0.005, min(1.0, 20000.0 / network_size))
            short_simulation = True
            print(f"Large network detected (size: {network_size}, conn_prob: {conn_prob:.4f})")
            print(f"Using scale factor {scale_factor} and short simulation with improved scaling")
        elif network_size > 10000:  # Medium network
            # For medium networks, light scaling
            scale_factor = max(0.05, min(1.0, 50000.0 / network_size))
            short_simulation = False
            print(f"Medium network detected (size: {network_size}, conn_prob: {conn_prob:.4f})")
            print(f"Using scale factor {scale_factor} with improved scaling")
        else:  # Small network
            # For small networks, minimal or no scaling
            scale_factor = 0.1 if network_size > 5000 else 1.0
            short_simulation = False
            print(f"Small network detected (size: {network_size}, conn_prob: {conn_prob:.4f})")
            print(f"Using scale factor {scale_factor} with improved scaling")
        
        if run_simulation(yaml_file, scale_factor, short_simulation, improved_scaling=True):
            successful_simulations.append(network_id)
        else:
            failed_simulations.append(network_id)
    
    # Print summary
    print(f"\n{'='*50}")
    print("IMPROVED SCALING SIMULATION BATCH COMPLETE")
    print(f"{'='*50}")
    print(f"Successful simulations: {len(successful_simulations)}")
    for network_id in successful_simulations:
        print(f"  - {network_id}")
    
    if failed_simulations:
        print(f"Failed simulations: {len(failed_simulations)}")
        for network_id in failed_simulations:
            print(f"  - {network_id}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] == "--full-scale":
            run_all_full_scale()
        elif sys.argv[1] == "--analyze-scaling":
            analyze_scaling_requirements()
        elif sys.argv[1] == "--improved-scaling":
            run_improved_scaling()
        else:
            main()
    else:
        main()