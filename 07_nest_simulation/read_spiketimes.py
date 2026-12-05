#!/usr/bin/env python3
"""
Script to read and display spiketimes from simulation pickle files.
"""

import glob
import pickle
import sys
import os
import numpy as np


def read_spiketimes(pkl_file):
    """Read and display spiketimes from a pickle file."""
    if not os.path.exists(pkl_file):
        print(f"Error: File {pkl_file} not found")
        return
    
    try:
        with open(pkl_file, 'rb') as f:
            data = pickle.load(f)
        
        print(f"Spike times data from {pkl_file}:")
        print("=" * 50)
        
        # Check if data is a numpy array with the expected structure
        if isinstance(data, np.ndarray):
            if data.ndim == 2 and data.shape[0] == 2:
                times = data[0, :]
                senders = data[1, :]
                
                print(f"Total spikes recorded: {len(times)}")
                print(f"Time range: {np.min(times):.2f} - {np.max(times):.2f} ms")
                min_neuron_id = int(np.min(senders))
                max_neuron_id = int(np.max(senders))
                neuron_count = max_neuron_id - min_neuron_id + 1
                print(f"Neuron ID range  : {min_neuron_id} - {max_neuron_id} ({neuron_count} neurons)")
                
                # Separate excitatory and inhibitory spikes if possible
                # Assuming neurons 1-N_E are excitatory, N_E+1 to N_E+N_I are inhibitory
                # As we don't have N_E here, we'll just show some basic statistics
                
                unique_senders, sender_counts = np.unique(senders, return_counts=True)
                print(f"Active neurons   : {len(unique_senders)}")
                
                if len(sender_counts) > 0:
                    print(f"Average spikes per neuron: {np.mean(sender_counts):.2f}")
                    print(f"Max spikes from a single neuron: {np.max(sender_counts)}")
                    print(f"Min spikes from a single neuron: {np.min(sender_counts)}")
                
                # Show some sample data
                print(f"\nFirst 10 spike events:")
                for i in range(min(10, len(times))):
                    print(f"  Time: {times[i]:.2f} ms, Neuron ID: {int(senders[i])}")
                
                if len(times) > 10:
                    print(f"  ... ({len(times) - 10} more spikes)")
                    
                return data
            else:
                print(f"Unexpected array shape: {data.shape}")
        else:
            print(f"Unexpected data type: {type(data)}")
            print(f"Data: {data}")
            
    except Exception as e:
        print(f"Error reading {pkl_file}: {e}")
        return None


def compare_spiketimes():
    """Compare spiketimes from different networks."""
    pkl_dir = "yaml_nest/pkl_files"
    if not os.path.exists(pkl_dir):
        print(f"Directory {pkl_dir} not found")
        return
    
    # spiketimes_files = [f for f in os.listdir(pkl_dir) if f.endswith('_spiketimes.pkl')]
    spiketimes_files = sorted(glob.glob(os.path.join(pkl_dir, "*", "*_spiketimes.pkl")))
    print(f"Found {len(spiketimes_files)} spiketimes files")
    
    stats = {}
    for file in spiketimes_files:
        network_name = os.path.basename(file).replace('_spiketimes.pkl', '')
        full_path = file
        print(f"\n{network_name}:")
        data = read_spiketimes(full_path)
        if data is not None and isinstance(data, np.ndarray) and data.ndim == 2 and data.shape[0] == 2:
            times = data[0, :]
            senders = data[1, :]
            
            min_neuron_id = int(np.min(senders))
            max_neuron_id = int(np.max(senders))
            neuron_count = max_neuron_id - min_neuron_id + 1
            
            stats[network_name] = {
                'total_spikes': len(times),
                'time_range': (np.min(times), np.max(times)) if len(times) > 0 else (0, 0),
                'neuron_range': (min_neuron_id, max_neuron_id, neuron_count),
                'active_neurons': len(np.unique(senders))
            }
            print(f"  Total spikes: {stats[network_name]['total_spikes']}")
            print(f"  Time range: {stats[network_name]['time_range'][0]:.2f} - {stats[network_name]['time_range'][1]:.2f} ms")
            print(f"  Neuron range: {stats[network_name]['neuron_range'][0]} - {stats[network_name]['neuron_range'][1]} ({stats[network_name]['neuron_range'][2]} neurons)")
            print(f"  Active neurons: {stats[network_name]['active_neurons']}")


def read_all_spiketimes():
    """Read all spiketimes files available in the storage directory."""
    return compare_spiketimes()


def main():
    """Main function."""
    if len(sys.argv) < 2:
        # By default, read all available files
        read_all_spiketimes()
    elif sys.argv[1] == "--compare":
        compare_spiketimes()
    else:
        pkl_file = sys.argv[1]
        read_spiketimes(pkl_file)


if __name__ == "__main__":
    main()