#!/usr/bin/env python3
"""
Script to read and display results from simulation pickle files.
"""

import glob
import os
import pickle
import sys

def read_results(pkl_file):
    """Read and display results from a pickle file."""
    if not os.path.exists(pkl_file):
        print(f"Error: File {pkl_file} not found")
        return
    
    try:
        with open(pkl_file, 'rb') as f:
            data = pickle.load(f)
        
        print(f"Results from {pkl_file}:")
        print("=" * 50)
        
        if isinstance(data, dict):
            # Display firing rates if available
            if 'e_rate' in data:
                print(f"Excitatory firing rate: {data['e_rate']:.3f} Hz")
            if 'i_rate' in data:
                print(f"Inhibitory firing rate: {data['i_rate']:.3f} Hz")
            if 'e_rate' in data and 'i_rate' in data and data['i_rate'] > 0:
                print(f"Ratio E/I: {data['e_rate']/data['i_rate']:.3f}")
            elif 'e_rate' in data and 'i_rate' in data:
                print("Ratio E/I: undefined (I rate is 0)")
                
            # Display other keys
            print("\nOther data keys:")
            for key in data.keys():
                if key not in ['e_rate', 'i_rate']:
                    print(f"  {key}: {type(data[key])}")
                    
            # Display network parameters if available
            if 'network_params' in data:
                net_params = data['network_params']
                if 'net_dict' in net_params:
                    net_dict = net_params['net_dict']
                    print(f"\nNetwork parameters:")
                    print(f"  Network ID: {net_dict.get('network_id', 'Unknown')}")
                    print(f"  N_E: {net_dict.get('N_E', 'Unknown')}")
                    print(f"  N_I: {net_dict.get('N_I', 'Unknown')}")
                    print(f"  Connection probability: {net_dict.get('p', 'Unknown')}")
                    print(f"  Synaptic weight (j): {net_dict.get('j', 'Unknown')}")
                    print(f"  External input (nu_ext): {net_dict.get('nu_ext', 'Unknown')}")
        else:
            print(f"Data type: {type(data)}")
            print(f"Data: {data}")
            
        return data
            
    except Exception as e:
        print(f"Error reading {pkl_file}: {e}")
        return None

def compare_results():
    """Compare results from different networks."""
    pkl_dir = "yaml_nest/pkl_files"
    if not os.path.exists(pkl_dir):
        print(f"Directory {pkl_dir} not found")
        return
    
    results_files = sorted(glob.glob(os.path.join(pkl_dir, "*", "*_results.pkl")))
    print(f"Found {len(results_files)} results files")
    
    results = {}
    for full_path in results_files:
        file = os.path.basename(full_path)
        network_name = file.replace('_results.pkl', '')
        print(f"\n{network_name}:")
        data = read_results(full_path)
        if data and 'e_rate' in data and 'i_rate' in data:
            results[network_name] = {
                'e_rate': data['e_rate'],
                'i_rate': data['i_rate']
            }
            print(f"  E: {data['e_rate']:.2f} Hz, I: {data['i_rate']:.2f} Hz")
    
    return results

def read_all_results():
    """Read all results files available in the storage directory."""
    return compare_results()

def main():
    """Main function."""
    if len(sys.argv) < 2:
        # By default, read all available files
        read_all_results()
    elif sys.argv[1] == "--compare":
        compare_results()
    else:
        pkl_file = sys.argv[1]
        read_results(pkl_file)

if __name__ == "__main__":
    main()