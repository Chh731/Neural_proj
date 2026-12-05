#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plotting script for PyNN simulation results."""

import argparse
import glob
import os
import pickle
import sys
from collections import defaultdict
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns  
from matplotlib import cm
from matplotlib.colors import ListedColormap
from matplotlib.tri import Triangulation, TriAnalyzer, UniformTriRefiner  
from scipy.interpolate import griddata 


def find_latest_results_dir():
    """Find the latest date directory in Results folder."""
    from pynml.paths import PYNN_RESULTS_DIR
    results_base = str(PYNN_RESULTS_DIR)
    if not os.path.exists(results_base):
        raise FileNotFoundError(f"Results directory not found: {results_base}")
    
    date_dirs = [d for d in os.listdir(results_base) 
                 if os.path.isdir(os.path.join(results_base, d))]
    
    if not date_dirs:
        raise FileNotFoundError("No date directories found in Results folder")
    
    # Sort by name (which should be by date)
    latest_date_dir = sorted(date_dirs)[-1]
    return os.path.join(results_base, latest_date_dir)


def load_pynn_data(filepath):
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    return data


def identify_network(filepath):
    filename = os.path.basename(filepath)
    # Remove .pkl extension
    if filename.endswith('.pkl'):
        filename = filename[:-4]
    
    # Split filename by underscores
    parts = filename.split('_')
    
    # Check if it matches our expected pattern (at least 5 parts)
    if len(parts) < 5:
        return None, None, None, None, None
    
    # Extract components
    # Network name consists of parts from index 0 up to the 4th from last (benchmark position)
    # This handles both single-part (TC2CT) and multi-part (TC2IT4_IT2CT) network names
    network_parts_count = len(parts) - 4  # Everything except the last 4 components
    network_name = '_'.join(parts[:network_parts_count])  # Join network name parts with underscores
    benchmark = parts[-4]     # COBA or CUBA
    neuron_type_raw = parts[-3]  # exc or inh
    simulator = parts[-2]     # nest or neuron
    timestamp = parts[-1]         # timestamp
    
    # Map neuron type
    neuron_types = {
        'exc': 'exc',
        'inh': 'inh'
    }
    neuron_type = neuron_types.get(neuron_type_raw)
    if not neuron_type:
        return None, None, benchmark, None, timestamp
    # Validate simulator
    valid_simulators = {'nest', 'neuron', 'brain', 'arbor'}
    if simulator not in valid_simulators:
        return network_name, neuron_type, benchmark, None, timestamp
    
    return network_name, neuron_type, benchmark, simulator, timestamp


def plot_population_membrane_potential(exc_data, inh_data, COBA_data=None, CUBA_data=None, title="Population Membrane Potential", save_path=None):
    # Extract voltage data for excitatory population
    exc_voltage_traces = []
    time_points = None
    
    # Handle Neo data structure for voltage recordings
    if hasattr(exc_data, 'segments') and len(exc_data.segments) > 0:
        segment = exc_data.segments[0]
        if hasattr(segment, 'analogsignals') and len(segment.analogsignals) > 0:
            for signal in segment.analogsignals:
                # Each analog signal contains voltage data
                if len(signal) > 0:
                    # Convert quantities to regular arrays
                    voltage_values = np.array(signal)  # Shape: (time_points, neurons)
                    time_points = np.array(signal.times)  # Time points in ms
                    
                    # Store voltage traces for each recorded neuron
                    for neuron_idx in range(voltage_values.shape[1]):
                        exc_voltage_traces.append(voltage_values[:, neuron_idx])
    
    # Extract voltage data for inhibitory population
    inh_voltage_traces = []
    
    if hasattr(inh_data, 'segments') and len(inh_data.segments) > 0:
        segment = inh_data.segments[0]
        if hasattr(segment, 'analogsignals') and len(segment.analogsignals) > 0:
            for signal in segment.analogsignals:
                # Each analog signal contains voltage data
                if len(signal) > 0:
                    # Convert quantities to regular arrays
                    voltage_values = np.array(signal)  # Shape: (time_points, neurons)
                    # Use time points from excitatory data if not already set
                    if time_points is None:
                        time_points = np.array(signal.times)  # Time points in ms
                    
                    # Store voltage traces for each recorded neuron
                    for neuron_idx in range(voltage_values.shape[1]):
                        inh_voltage_traces.append(voltage_values[:, neuron_idx])
    
    # Extract voltage data for COBA benchmark (excitatory)
    COBA_exc_voltage_traces = []
    
    if COBA_data is not None and 'exc' in COBA_data:
        COBA_exc_data = COBA_data['exc']
        if hasattr(COBA_exc_data, 'segments') and len(COBA_exc_data.segments) > 0:
            segment = COBA_exc_data.segments[0]
            if hasattr(segment, 'analogsignals') and len(segment.analogsignals) > 0:
                for signal in segment.analogsignals:
                    # Each analog signal contains voltage data
                    if len(signal) > 0:
                        # Convert quantities to regular arrays
                        voltage_values = np.array(signal)  # Shape: (time_points, neurons)
                        # Use time points from excitatory data if not already set
                        if time_points is None:
                            time_points = np.array(signal.times)  # Time points in ms
                        
                        # Store voltage traces for each recorded neuron
                        for neuron_idx in range(voltage_values.shape[1]):
                            COBA_exc_voltage_traces.append(voltage_values[:, neuron_idx])
    
    # Extract voltage data for COBA benchmark (inhibitory)
    COBA_inh_voltage_traces = []
    
    if COBA_data is not None and 'inh' in COBA_data:
        COBA_inh_data = COBA_data['inh']
        if hasattr(COBA_inh_data, 'segments') and len(COBA_inh_data.segments) > 0:
            segment = COBA_inh_data.segments[0]
            if hasattr(segment, 'analogsignals') and len(segment.analogsignals) > 0:
                for signal in segment.analogsignals:
                    # Each analog signal contains voltage data
                    if len(signal) > 0:
                        # Convert quantities to regular arrays
                        voltage_values = np.array(signal)  # Shape: (time_points, neurons)
                        # Use time points from excitatory data if not already set
                        if time_points is None:
                            time_points = np.array(signal.times)  # Time points in ms
                        
                        # Store voltage traces for each recorded neuron
                        for neuron_idx in range(voltage_values.shape[1]):
                            COBA_inh_voltage_traces.append(voltage_values[:, neuron_idx])
    
    # Extract voltage data for CUBA benchmark (excitatory)
    CUBA_exc_voltage_traces = []
    
    if CUBA_data is not None and 'exc' in CUBA_data:
        CUBA_exc_data = CUBA_data['exc']
        if hasattr(CUBA_exc_data, 'segments') and len(CUBA_exc_data.segments) > 0:
            segment = CUBA_exc_data.segments[0]
            if hasattr(segment, 'analogsignals') and len(segment.analogsignals) > 0:
                for signal in segment.analogsignals:
                    # Each analog signal contains voltage data
                    if len(signal) > 0:
                        # Convert quantities to regular arrays
                        voltage_values = np.array(signal)  # Shape: (time_points, neurons)
                        # Use time points from excitatory data if not already set
                        if time_points is None:
                            time_points = np.array(signal.times)  # Time points in ms
                        
                        # Store voltage traces for each recorded neuron
                        for neuron_idx in range(voltage_values.shape[1]):
                            CUBA_exc_voltage_traces.append(voltage_values[:, neuron_idx])
    
    # Extract voltage data for CUBA benchmark (inhibitory)
    CUBA_inh_voltage_traces = []
    
    if CUBA_data is not None and 'inh' in CUBA_data:
        CUBA_inh_data = CUBA_data['inh']
        if hasattr(CUBA_inh_data, 'segments') and len(CUBA_inh_data.segments) > 0:
            segment = CUBA_inh_data.segments[0]
            if hasattr(segment, 'analogsignals') and len(segment.analogsignals) > 0:
                for signal in segment.analogsignals:
                    # Each analog signal contains voltage data
                    if len(signal) > 0:
                        # Convert quantities to regular arrays
                        voltage_values = np.array(signal)  # Shape: (time_points, neurons)
                        # Use time points from excitatory data if not already set
                        if time_points is None:
                            time_points = np.array(signal.times)  # Time points in ms
                        
                        # Store voltage traces for each recorded neuron
                        for neuron_idx in range(voltage_values.shape[1]):
                            CUBA_inh_voltage_traces.append(voltage_values[:, neuron_idx])
    
    if len(exc_voltage_traces) == 0 and len(inh_voltage_traces) == 0 and \
       len(COBA_exc_voltage_traces) == 0 and len(COBA_inh_voltage_traces) == 0 and \
       len(CUBA_exc_voltage_traces) == 0 and len(CUBA_inh_voltage_traces) == 0:
        print("No voltage data found to plot")
        return False
    
    # Prepare data for seaborn
    data = []
    if len(exc_voltage_traces) > 0 and time_points is not None:
        exc_mean_voltage = np.mean(np.array(exc_voltage_traces), axis=0)
        exc_std_voltage = np.std(np.array(exc_voltage_traces), axis=0)
        for t, mean_v, std_v in zip(time_points, exc_mean_voltage, exc_std_voltage):
            data.append({'time': t, 'mean_voltage': mean_v, 'std_voltage': std_v, 'population': 'Excitatory'})
            
    if len(inh_voltage_traces) > 0 and time_points is not None:
        inh_mean_voltage = np.mean(np.array(inh_voltage_traces), axis=0)
        inh_std_voltage = np.std(np.array(inh_voltage_traces), axis=0)
        for t, mean_v, std_v in zip(time_points, inh_mean_voltage, inh_std_voltage):
            data.append({'time': t, 'mean_voltage': mean_v, 'std_voltage': std_v, 'population': 'Inhibitory'})
    
    if len(COBA_exc_voltage_traces) > 0 and time_points is not None:
        COBA_exc_mean_voltage = np.mean(np.array(COBA_exc_voltage_traces), axis=0)
        COBA_exc_std_voltage = np.std(np.array(COBA_exc_voltage_traces), axis=0)
        for t, mean_v, std_v in zip(time_points, COBA_exc_mean_voltage, COBA_exc_std_voltage):
            data.append({'time': t, 'mean_voltage': mean_v, 'std_voltage': std_v, 'population': 'COBA_Excitatory'})
    
    if len(COBA_inh_voltage_traces) > 0 and time_points is not None:
        COBA_inh_mean_voltage = np.mean(np.array(COBA_inh_voltage_traces), axis=0)
        COBA_inh_std_voltage = np.std(np.array(COBA_inh_voltage_traces), axis=0)
        for t, mean_v, std_v in zip(time_points, COBA_inh_mean_voltage, COBA_inh_std_voltage):
            data.append({'time': t, 'mean_voltage': mean_v, 'std_voltage': std_v, 'population': 'COBA_Inhibitory'})
    
    if len(CUBA_exc_voltage_traces) > 0 and time_points is not None:
        CUBA_exc_mean_voltage = np.mean(np.array(CUBA_exc_voltage_traces), axis=0)
        CUBA_exc_std_voltage = np.std(np.array(CUBA_exc_voltage_traces), axis=0)
        for t, mean_v, std_v in zip(time_points, CUBA_exc_mean_voltage, CUBA_exc_std_voltage):
            data.append({'time': t, 'mean_voltage': mean_v, 'std_voltage': std_v, 'population': 'CUBA_Excitatory'})
    
    if len(CUBA_inh_voltage_traces) > 0 and time_points is not None:
        CUBA_inh_mean_voltage = np.mean(np.array(CUBA_inh_voltage_traces), axis=0)
        CUBA_inh_std_voltage = np.std(np.array(CUBA_inh_voltage_traces), axis=0)
        for t, mean_v, std_v in zip(time_points, CUBA_inh_mean_voltage, CUBA_inh_std_voltage):
            data.append({'time': t, 'mean_voltage': mean_v, 'std_voltage': std_v, 'population': 'CUBA_Inhibitory'})

    df = pd.DataFrame(data, columns=['time', 'mean_voltage', 'std_voltage', 'population'])
    
    # Create voltage vs time plot using seaborn
    f, ax = plt.subplots(figsize=(14, 8))  # Increased figure size for better readability
    
    # Define color palette for all possible populations with clearer distinctions
    # Following neuroscience convention: red for excitatory (warm), blue for inhibitory (cool)
    palette = {
        'Excitatory': '#d62728',          # Standard red for excitatory
        'Inhibitory': '#1f77b4',          # Standard blue for inhibitory
        'COBA_Excitatory': '#ff7f0e',     # Orange (warm) for COBA excitatory
        'COBA_Inhibitory': "#33ff96",     # Light blue (cool) for COBA inhibitory
        'CUBA_Excitatory': '#ff3333',     # Bright red (warm) for CUBA excitatory
        'CUBA_Inhibitory': '#66ccff'      # Cyan blue (cool) for CUBA inhibitory
    }
    
    # Filter palette to only include populations that are present in the data
    available_populations = df['population'].unique()
    filtered_palette = {pop: palette[pop] for pop in available_populations if pop in palette}
    
    # Plot mean voltage for each population
    if not df.empty:
        sns.lineplot(data=df, x='time', y='mean_voltage', hue='population', 
                    palette=filtered_palette, linewidth=2.5, ax=ax)
        
        # Customize axes labels
        ax.set_xlabel('Time (ms)', fontsize=14, fontweight='bold')
        ax.set_ylabel('Membrane Potential (mV)', fontsize=14, fontweight='bold')
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.set_xlim(0, 500)  # Set x-axis to 0-500 ms as requested
        
        # Customize grid
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # Add standard deviation as shaded area
        for pop_type in available_populations:
            pop_data = df[df['population'] == pop_type]
            if not pop_data.empty and pop_type in palette:
                ax.fill_between(pop_data['time'], 
                               pop_data['mean_voltage'] - pop_data['std_voltage'],
                               pop_data['mean_voltage'] + pop_data['std_voltage'],
                               interpolate=True, alpha=0.2, color=palette[pop_type])
        
        # Customize legend
        ax.legend(title='Population', title_fontsize=12, fontsize=11, 
                 loc='upper right', framealpha=0.9)
        
        # Improve overall appearance
        sns.despine(trim=True)
        plt.tight_layout()
                            
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')  # Increased DPI for better quality
        print(f"Population membrane potential plot saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()
    return True


def plot_separate_spike_rates(exc_data, inh_data, COBA_data=None, CUBA_data=None, title="Spike Rates", save_path=None):
    # Calculate spike rates for excitatory neurons (in Hz)
    exc_spike_rates = []
    duration_ms = 150  # Simulation duration from plot settings
    
    if hasattr(exc_data, 'segments') and len(exc_data.segments) > 0:
        segment = exc_data.segments[0]
        if hasattr(segment, 'spiketrains') and len(segment.spiketrains) > 0:
            for spiketrain in segment.spiketrains:
                num_spikes = len(spiketrain)
                firing_rate = (num_spikes / duration_ms) * 1000  # Convert to Hz
                exc_spike_rates.append(firing_rate)
    
    # Calculate spike rates for inhibitory neurons (in Hz)
    inh_spike_rates = []
    
    if hasattr(inh_data, 'segments') and len(inh_data.segments) > 0:
        segment = inh_data.segments[0]
        if hasattr(segment, 'spiketrains') and len(segment.spiketrains) > 0:
            for spiketrain in segment.spiketrains:
                num_spikes = len(spiketrain)
                firing_rate = (num_spikes / duration_ms) * 1000  # Convert to Hz
                inh_spike_rates.append(firing_rate)
    
    # Calculate spike rates for COBA benchmark (excitatory neurons)
    COBA_exc_spike_rates = []
    
    if COBA_data is not None and 'exc' in COBA_data:
        COBA_exc_data = COBA_data['exc']
        if hasattr(COBA_exc_data, 'segments') and len(COBA_exc_data.segments) > 0:
            segment = COBA_exc_data.segments[0]
            if hasattr(segment, 'spiketrains') and len(segment.spiketrains) > 0:
                for spiketrain in segment.spiketrains:
                    num_spikes = len(spiketrain)
                    firing_rate = (num_spikes / duration_ms) * 1000  # Convert to Hz
                    COBA_exc_spike_rates.append(firing_rate)
    
    # Calculate spike rates for COBA benchmark (inhibitory neurons)
    COBA_inh_spike_rates = []
    
    if COBA_data is not None and 'inh' in COBA_data:
        COBA_inh_data = COBA_data['inh']
        if hasattr(COBA_inh_data, 'segments') and len(COBA_inh_data.segments) > 0:
            segment = COBA_inh_data.segments[0]
            if hasattr(segment, 'spiketrains') and len(segment.spiketrains) > 0:
                for spiketrain in segment.spiketrains:
                    num_spikes = len(spiketrain)
                    firing_rate = (num_spikes / duration_ms) * 1000  # Convert to Hz
                    COBA_inh_spike_rates.append(firing_rate)
    
    # Calculate spike rates for CUBA benchmark (excitatory neurons)
    CUBA_exc_spike_rates = []
    
    if CUBA_data is not None and 'exc' in CUBA_data:
        CUBA_exc_data = CUBA_data['exc']
        if hasattr(CUBA_exc_data, 'segments') and len(CUBA_exc_data.segments) > 0:
            segment = CUBA_exc_data.segments[0]
            if hasattr(segment, 'spiketrains') and len(segment.spiketrains) > 0:
                for spiketrain in segment.spiketrains:
                    num_spikes = len(spiketrain)
                    firing_rate = (num_spikes / duration_ms) * 1000  # Convert to Hz
                    CUBA_exc_spike_rates.append(firing_rate)
    
    # Calculate spike rates for CUBA benchmark (inhibitory neurons)
    CUBA_inh_spike_rates = []
    
    if CUBA_data is not None and 'inh' in CUBA_data:
        CUBA_inh_data = CUBA_data['inh']
        if hasattr(CUBA_inh_data, 'segments') and len(CUBA_inh_data.segments) > 0:
            segment = CUBA_inh_data.segments[0]
            if hasattr(segment, 'spiketrains') and len(segment.spiketrains) > 0:
                for spiketrain in segment.spiketrains:
                    num_spikes = len(spiketrain)
                    firing_rate = (num_spikes / duration_ms) * 1000  # Convert to Hz
                    CUBA_inh_spike_rates.append(firing_rate)
    
    # Calculate mean rates
    mean_exc = float(np.mean(exc_spike_rates)) if exc_spike_rates else 0.0
    mean_inh = float(np.mean(inh_spike_rates)) if inh_spike_rates else 0.0
    mean_COBA_exc = float(np.mean(COBA_exc_spike_rates)) if COBA_exc_spike_rates else 0.0
    mean_COBA_inh = float(np.mean(COBA_inh_spike_rates)) if COBA_inh_spike_rates else 0.0
    mean_CUBA_exc = float(np.mean(CUBA_exc_spike_rates)) if CUBA_exc_spike_rates else 0.0
    mean_CUBA_inh = float(np.mean(CUBA_inh_spike_rates)) if CUBA_inh_spike_rates else 0.0
    
    # Create bihistogram using matplotlib with continuous line representation
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Combine all rates for common binning
    all_rates = []
    if exc_spike_rates:
        all_rates.extend(exc_spike_rates)
    if inh_spike_rates:
        all_rates.extend(inh_spike_rates)
    if COBA_exc_spike_rates:
        all_rates.extend(COBA_exc_spike_rates)
    if COBA_inh_spike_rates:
        all_rates.extend(COBA_inh_spike_rates)
    if CUBA_exc_spike_rates:
        all_rates.extend(CUBA_exc_spike_rates)
    if CUBA_inh_spike_rates:
        all_rates.extend(CUBA_inh_spike_rates)
    
    if all_rates and (len(exc_spike_rates) > 1 or len(inh_spike_rates) > 1 or 
                      len(COBA_exc_spike_rates) > 1 or len(COBA_inh_spike_rates) > 1 or
                      len(CUBA_exc_spike_rates) > 1 or len(CUBA_inh_spike_rates) > 1):
        # Define common bins for all histograms
        bin_width = 1.0
        max_rate = max(all_rates) if all_rates else 50
        bins = np.arange(0, max(max_rate, 50) + bin_width, bin_width)
        
        # Plot continuous distribution for main excitatory neurons (positive, on top)
        if len(exc_spike_rates) > 1:
            try:
                from scipy.stats import gaussian_kde
                kde_exc = gaussian_kde(exc_spike_rates)
                x_exc = np.linspace(0, min(max_rate, 50), 300)
                y_exc = kde_exc(x_exc) * len(exc_spike_rates) * bin_width  # Scale to match histogram scale
                
                # Plot continuous line for excitatory
                ax.plot(x_exc, y_exc, color='#d62728', linewidth=2.5, alpha=0.9, label='Excitatory')
                ax.fill_between(x_exc, y_exc, alpha=0.3, color='#d62728')
                
                # Add individual data points as rug plot
                if len(exc_spike_rates) < 1000:  # Avoid overcrowding
                    y_jitter = np.random.normal(np.max(y_exc) * 0.1, np.max(y_exc) * 0.02, len(exc_spike_rates))
                    ax.scatter(exc_spike_rates, y_jitter, color='#d62728', alpha=0.5, s=10, zorder=5)
            except Exception as e:
                # Fallback to histogram if KDE fails
                ax.hist(exc_spike_rates, bins=bins, color='#d62728', alpha=0.7,
                       label='Excitatory', linewidth=0.7, edgecolor='#8c1515')
        
        # Plot continuous distribution for main inhibitory neurons (negative, on bottom)
        if len(inh_spike_rates) > 1:
            try:
                from scipy.stats import gaussian_kde
                kde_inh = gaussian_kde(inh_spike_rates)
                x_inh = np.linspace(0, min(max_rate, 50), 300)
                y_inh = -kde_inh(x_inh) * len(inh_spike_rates) * bin_width  # Scale and invert
                
                # Plot continuous line for inhibitory
                ax.plot(x_inh, y_inh, color='#1f77b4', linewidth=2.5, alpha=0.9, label='Inhibitory')
                ax.fill_between(x_inh, y_inh, alpha=0.3, color='#1f77b4')
                
                # Add individual data points as rug plot
                if len(inh_spike_rates) < 1000:  # Avoid overcrowding
                    y_jitter = np.random.normal(0, np.max(np.abs(y_inh)) * 0.02, len(inh_spike_rates))
                    ax.scatter(inh_spike_rates, -np.abs(y_jitter), color='#1f77b4', alpha=0.5, s=10, zorder=5)
            except Exception as e:
                # Fallback to histogram if KDE fails
                ax.hist(inh_spike_rates, bins=bins, weights=-np.ones(len(inh_spike_rates)),
                       color='#1f77b4', alpha=0.7, label='Inhibitory', linewidth=0.7, edgecolor='#124c70')
        
        # Plot continuous distribution for COBA excitatory neurons (positive, slightly lower)
        if len(COBA_exc_spike_rates) > 1:
            try:
                from scipy.stats import gaussian_kde
                kde_coba_exc = gaussian_kde(COBA_exc_spike_rates)
                x_coba_exc = np.linspace(0, min(max_rate, 50), 300)
                y_coba_exc = kde_coba_exc(x_coba_exc) * len(COBA_exc_spike_rates) * bin_width * 0.7  # Scaled down
                
                # Plot continuous line for COBA excitatory
                ax.plot(x_coba_exc, y_coba_exc, color='#cb0eff', linewidth=2, alpha=0.8, label='COBA Excitatory')
                ax.fill_between(x_coba_exc, y_coba_exc, alpha=0.2, color='#cb0eff')
                
                # Add individual data points as rug plot
                if len(COBA_exc_spike_rates) < 1000:  # Avoid overcrowding
                    y_jitter = np.random.normal(np.max(y_coba_exc) * 0.1, np.max(y_coba_exc) * 0.02, len(COBA_exc_spike_rates))
                    ax.scatter(COBA_exc_spike_rates, y_jitter, color='#cb0eff', alpha=0.4, s=8, zorder=4)
            except Exception as e:
                # Fallback to histogram if KDE fails
                ax.hist(COBA_exc_spike_rates, bins=bins, color='#cb0eff', alpha=0.5,
                       label='COBA Excitatory', linewidth=0.5, edgecolor='#8a00aa')
        
        # Plot continuous distribution for COBA inhibitory neurons (negative, slightly higher)
        if len(COBA_inh_spike_rates) > 1:
            try:
                from scipy.stats import gaussian_kde
                kde_coba_inh = gaussian_kde(COBA_inh_spike_rates)
                x_coba_inh = np.linspace(0, min(max_rate, 50), 300)
                y_coba_inh = -kde_coba_inh(x_coba_inh) * len(COBA_inh_spike_rates) * bin_width * 0.7  # Scaled down and inverted
                
                # Plot continuous line for COBA inhibitory
                ax.plot(x_coba_inh, y_coba_inh, color='#33ffbe', linewidth=2, alpha=0.8, label='COBA Inhibitory')
                ax.fill_between(x_coba_inh, y_coba_inh, alpha=0.2, color='#33ffbe')
                
                # Add individual data points as rug plot
                if len(COBA_inh_spike_rates) < 1000:  # Avoid overcrowding
                    y_jitter = np.random.normal(0, np.max(np.abs(y_coba_inh)) * 0.02, len(COBA_inh_spike_rates))
                    ax.scatter(COBA_inh_spike_rates, -np.abs(y_jitter), color='#33ffbe', alpha=0.4, s=8, zorder=4)
            except Exception as e:
                # Fallback to histogram if KDE fails
                ax.hist(COBA_inh_spike_rates, bins=bins, weights=-np.ones(len(COBA_inh_spike_rates)),
                       color='#33ffbe', alpha=0.5, label='COBA Inhibitory', linewidth=0.5, edgecolor='#00aa77')
        
        # Plot continuous distribution for CUBA excitatory neurons (positive, lowest)
        if len(CUBA_exc_spike_rates) > 1:
            try:
                from scipy.stats import gaussian_kde
                kde_cuba_exc = gaussian_kde(CUBA_exc_spike_rates)
                x_cuba_exc = np.linspace(0, min(max_rate, 50), 300)
                y_cuba_exc = kde_cuba_exc(x_cuba_exc) * len(CUBA_exc_spike_rates) * bin_width * 0.5  # Scaled down more
                
                # Plot continuous line for CUBA excitatory
                ax.plot(x_cuba_exc, y_cuba_exc, color='#ff8f33', linewidth=1.5, alpha=0.7, label='CUBA Excitatory')
                ax.fill_between(x_cuba_exc, y_cuba_exc, alpha=0.15, color='#ff8f33')
                
                # Add individual data points as rug plot
                if len(CUBA_exc_spike_rates) < 1000:  # Avoid overcrowding
                    y_jitter = np.random.normal(np.max(y_cuba_exc) * 0.1, np.max(y_cuba_exc) * 0.02, len(CUBA_exc_spike_rates))
                    ax.scatter(CUBA_exc_spike_rates, y_jitter, color='#ff8f33', alpha=0.3, s=6, zorder=3)
            except Exception as e:
                # Fallback to histogram if KDE fails
                ax.hist(CUBA_exc_spike_rates, bins=bins, color='#ff8f33', alpha=0.4,
                       label='CUBA Excitatory', linewidth=0.3, edgecolor='#cc6600')
        
        # Plot continuous distribution for CUBA inhibitory neurons (negative, highest)
        if len(CUBA_inh_spike_rates) > 1:
            try:
                from scipy.stats import gaussian_kde
                kde_cuba_inh = gaussian_kde(CUBA_inh_spike_rates)
                x_cuba_inh = np.linspace(0, min(max_rate, 50), 300)
                y_cuba_inh = -kde_cuba_inh(x_cuba_inh) * len(CUBA_inh_spike_rates) * bin_width * 0.5  # Scaled down more and inverted
                
                # Plot continuous line for CUBA inhibitory
                ax.plot(x_cuba_inh, y_cuba_inh, color='#8a66ff', linewidth=1.5, alpha=0.7, label='CUBA Inhibitory')
                ax.fill_between(x_cuba_inh, y_cuba_inh, alpha=0.15, color='#8a66ff')
                
                # Add individual data points as rug plot
                if len(CUBA_inh_spike_rates) < 1000:  # Avoid overcrowding
                    y_jitter = np.random.normal(0, np.max(np.abs(y_cuba_inh)) * 0.02, len(CUBA_inh_spike_rates))
                    ax.scatter(CUBA_inh_spike_rates, -np.abs(y_jitter), color='#8a66ff', alpha=0.3, s=6, zorder=3)
            except Exception as e:
                # Fallback to histogram if KDE fails
                ax.hist(CUBA_inh_spike_rates, bins=bins, weights=-np.ones(len(CUBA_inh_spike_rates)),
                       color='#8a66ff', alpha=0.4, label='CUBA Inhibitory', linewidth=0.3, edgecolor='#5533cc')
        
        # Add horizontal line at y=0
        ax.axhline(0, color='black', linewidth=1)
        
        # Add vertical lines and text for mean values
        ylim = ax.get_ylim()
        y_range = ylim[1] - ylim[0]
        
        # Position mean annotations based on the data present
        positions = {
            'exc': 0.9,
            'inh': 0.1,
            'coba_exc': 0.75,
            'coba_inh': 0.25,
            'cuba_exc': 0.65,
            'cuba_inh': 0.35
        }
        
        # Draw mean lines with better positioning
        mean_values = [
            (mean_exc, '#d62728', 'Mean Exc', positions['exc']),
            (mean_inh, '#1f77b4', 'Mean Inh', positions['inh']),
            (mean_COBA_exc, '#cb0eff', 'Mean COBA Exc', positions['coba_exc']),
            (mean_COBA_inh, '#33ffbe', 'Mean COBA Inh', positions['coba_inh']),
            (mean_CUBA_exc, '#ff8f33', 'Mean CUBA Exc', positions['cuba_exc']),
            (mean_CUBA_inh, '#8a66ff', 'Mean CUBA Inh', positions['cuba_inh'])
        ]
        
        for mean_val, color, label, pos_ratio in mean_values:
            if mean_val > 0:
                y_pos = ylim[0] + y_range * pos_ratio
                ax.axvline(mean_val, color=color, linestyle='--', linewidth=1.2, alpha=0.7)
                ax.text(mean_val, y_pos, label + f': {mean_val:.2f} Hz', 
                        ha='center', va='center', fontsize=8, color=color,
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7, edgecolor=color))
        
        ax.set_xlim(0, 50)
        ax.set_xlabel('Spike Rate (Hz)', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title(title, fontsize=14, pad=20)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3)
        
        # Style improvements
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(0.5)
        ax.spines['bottom'].set_linewidth(0.5)
    else:
        ax.set_title(f'{title} - Insufficient Data for Continuous Distribution', fontsize=14)
        ax.set_xlabel('Spike Rate (Hz)', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    if save_path:
        plt.savefig(save_path, dpi=500, bbox_inches='tight')
        print(f"Separate spike rates plot saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_merged_raster(exc_spikes_COBA, inh_spikes_COBA, exc_spikes_CUBA=None, inh_spikes_CUBA=None, n_samples=None, title="Neural Spike Raster and Bivariate Gaussian Data", save_path=None):
    """
    Create a combined visualization with neural spike raster plot (left), bivariate Gaussian plot (center), 
    and 3D bivariate Gaussian plot (right) in a 1x3 layout.
    
    Parameters
    ----------
    exc_spikes_COBA : object
        PyNN data object containing excitatory COBA spike data
    inh_spikes_COBA : object
        PyNN data object containing inhibitory COBA spike data
    exc_spikes_CUBA : object, optional
        PyNN data object containing excitatory CUBA spike data
    inh_spikes_CUBA : object, optional
        PyNN data object containing inhibitory CUBA spike data
    n_samples : int, optional
        Number of samples to generate for each Gaussian distribution. 
        If None, will use the actual number of samples from the neural data.
    title : str
        Title for the entire figure
    save_path : str
        Path to save the plot (if None, plot is displayed)
    """
    # Extract neural spike data for COBA
    exc_spikes_data_COBA = []
    
    if hasattr(exc_spikes_COBA, 'segments') and len(exc_spikes_COBA.segments) > 0:
        segment = exc_spikes_COBA.segments[0]
        if hasattr(segment, 'spiketrains') and len(segment.spiketrains) > 0:
            for i, spiketrain in enumerate(segment.spiketrains):
                if len(spiketrain) > 0:
                    spike_times = np.array(spiketrain.times)
                    for spike_time in spike_times:
                        exc_spikes_data_COBA.append({'time': spike_time, 'neuron_id': i, 'type': 'COBA_Excitatory'})
    
    # Extract inhibitory COBA spike data
    inh_spikes_data_COBA = []
    
    if hasattr(inh_spikes_COBA, 'segments') and len(inh_spikes_COBA.segments) > 0:
        segment = inh_spikes_COBA.segments[0]
        if hasattr(segment, 'spiketrains') and len(segment.spiketrains) > 0:
            for i, spiketrain in enumerate(segment.spiketrains):
                if len(spiketrain) > 0:
                    spike_times = np.array(spiketrain.times)
                    for spike_time in spike_times:
                        # Offset inhibitory neuron IDs to distinguish from excitatory
                        inh_spikes_data_COBA.append({'time': spike_time, 'neuron_id': i + 1000, 'type': 'COBA_Inhibitory'})
    
    # Extract neural spike data for CUBA (if provided)
    exc_spikes_data_CUBA = []
    
    if exc_spikes_CUBA is not None and hasattr(exc_spikes_CUBA, 'segments') and len(exc_spikes_CUBA.segments) > 0:
        segment = exc_spikes_CUBA.segments[0]
        if hasattr(segment, 'spiketrains') and len(segment.spiketrains) > 0:
            for i, spiketrain in enumerate(segment.spiketrains):
                if len(spiketrain) > 0:
                    spike_times = np.array(spiketrain.times)
                    for spike_time in spike_times:
                        # Offset neuron IDs to distinguish from COBA
                        exc_spikes_data_CUBA.append({'time': spike_time, 'neuron_id': i + 2000, 'type': 'CUBA_Excitatory'})
    
    # Extract inhibitory CUBA spike data (if provided)
    inh_spikes_data_CUBA = []
    
    if inh_spikes_CUBA is not None and hasattr(inh_spikes_CUBA, 'segments') and len(inh_spikes_CUBA.segments) > 0:
        segment = inh_spikes_CUBA.segments[0]
        if hasattr(segment, 'spiketrains') and len(segment.spiketrains) > 0:
            for i, spiketrain in enumerate(segment.spiketrains):
                if len(spiketrain) > 0:
                    spike_times = np.array(spiketrain.times)
                    for spike_time in spike_times:
                        # Offset inhibitory neuron IDs to distinguish from excitatory and COBA
                        inh_spikes_data_CUBA.append({'time': spike_time, 'neuron_id': i + 3000, 'type': 'CUBA_Inhibitory'})
    
    # Combine neural data into a single DataFrame
    all_spikes_data = exc_spikes_data_COBA + inh_spikes_data_COBA + exc_spikes_data_CUBA + inh_spikes_data_CUBA
    neural_df = pd.DataFrame(all_spikes_data)
    
    # Define the z function for contouring based on matplotlib example
    def function_z(x, y):
        r1 = np.sqrt((0.5 - x)**2 + (0.5 - y)**2)
        theta1 = np.arctan2(0.5 - x, 0.5 - y)
        r2 = np.sqrt((-x - 0.2)**2 + (-y - 0.2)**2)
        theta2 = np.arctan2(-x - 0.2, -y - 0.2)
        z = (4 * (np.exp((r1 / 10)**2) - 1) * 30. * np.cos(3. * theta1) +
          (np.exp((r2 / 10)**2) - 1) * 30. * np.cos(5. * theta2) +
          2 * (x**2 + y**2))
        return (np.max(z) - z) / (np.max(z) - np.min(z))

    # Determine number of samples for Gaussian data
    if n_samples is None:
        # Set a minimum and maximum for better visualization
        n_samples = max(100, min(len(neural_df), 5000))  # Between 100 and 5000 samples
    
    # Generate bivariate Gaussian data for each neuron type
    # COBA excitatory-like (dark red points)
    mean_COBA_exc = [2, 3]
    cov_COBA_exc = [[1.0, 0.5], [0.5, 1.0]]
    COBA_exc = np.random.multivariate_normal(mean_COBA_exc, cov_COBA_exc, n_samples)
    
    # COBA inhibitory-like (dark blue points)
    mean_COBA_inh = [5, 1]
    cov_COBA_inh = [[1.5, -0.3], [-0.3, 0.8]]
    COBA_inh = np.random.multivariate_normal(mean_COBA_inh, cov_COBA_inh, n_samples)
    
    # CUBA excitatory-like (orange points)
    mean_CUBA_exc = [1, 4]
    cov_CUBA_exc = [[0.8, 0.2], [0.2, 1.2]]
    CUBA_exc = np.random.multivariate_normal(mean_CUBA_exc, cov_CUBA_exc, n_samples)
    
    # CUBA inhibitory-like (cyan points)
    mean_CUBA_inh = [6, 2]
    cov_CUBA_inh = [[1.2, -0.4], [-0.4, 0.9]]
    CUBA_inh = np.random.multivariate_normal(mean_CUBA_inh, cov_CUBA_inh, n_samples)
    
    # Create DataFrame for Gaussian plotting
    data_COBA_exc = [{'x': sample[0], 'y': sample[1], 'type': 'COBA_Excitatory'} for sample in COBA_exc]
    data_COBA_inh = [{'x': sample[0], 'y': sample[1], 'type': 'COBA_Inhibitory'} for sample in COBA_inh]
    data_CUBA_exc = [{'x': sample[0], 'y': sample[1], 'type': 'CUBA_Excitatory'} for sample in CUBA_exc]
    data_CUBA_inh = [{'x': sample[0], 'y': sample[1], 'type': 'CUBA_Inhibitory'} for sample in CUBA_inh]
    all_gaussian_data = data_COBA_exc + data_COBA_inh + data_CUBA_exc + data_CUBA_inh
    
    # Create figure with subplots in a single row
    fig = plt.figure(figsize=(18, 6))  # Adjusted figure size for single row layout
    fig.suptitle(title)
    
    # Create subplots in a single row
    ax1 = plt.subplot(1, 3, 1)  # First subplot in a 1x3 grid
    
    # Define colors for each neuron type
    colors = ['darkred', 'darkblue', 'orange', 'cyan']
    labels = ['COBA Excitatory', 'COBA Inhibitory', 'CUBA Excitatory', 'CUBA Inhibitory']
    
    # Plot spike rasters for each neuron type using eventplot
    legend_elements = []
    all_neuron_ids = []  # Track all neuron IDs for setting y-axis limits
    
    if not neural_df.empty:
        # Print debug information
        print(f"Total neurons: {len(neural_df['neuron_id'].unique())}")
        print(f"Total spikes: {len(neural_df)}")
        print(f"Neuron types: {neural_df['type'].unique()}")
        
        # Group by neuron type and plot
        for i, (neuron_type, group) in enumerate(neural_df.groupby('type')):
            if not group.empty:
                print(f"Processing {neuron_type} with {len(group)} spikes")
                
                # Get all unique neuron IDs for this type
                neuron_ids = group['neuron_id'].unique()
                all_neuron_ids.extend(neuron_ids)
                print(f"Number of neurons in {neuron_type}: {len(neuron_ids)}")
                
                # For better performance, sample neurons if we have too many
                max_neurons_to_plot = 100  # Reduce for better visualization and performance
                
                if len(neuron_ids) > max_neurons_to_plot:
                    # Sample neurons to plot
                    np.random.seed(42)  # For reproducibility
                    neuron_ids = np.random.choice(neuron_ids, max_neurons_to_plot, replace=False)
                
                # Get spike times for each neuron
                spike_trains = [group[group['neuron_id'] == nid]['time'].values for nid in neuron_ids]
                
                # Check if we have data to plot
                if len(spike_trains) > 0 and any(len(train) > 0 for train in spike_trains):
                    # Create line offsets for each neuron (evenly spaced)
                    line_offsets = np.linspace(0, len(neuron_ids)-1, len(neuron_ids))
                                    
                    # Plot using eventplot with improved settings:
                    event_collection = ax1.eventplot(spike_trains, 
                                                    colors=colors[i], 
                                                    lineoffsets=line_offsets.tolist(),  # Convert numpy array to list
                                                    linelengths=1,
                                                    alpha=0.8,
                                                    linewidths=0.8)
                    
                    # Create custom legend element
                    from matplotlib.lines import Line2D
                    legend_elements.append(Line2D([0], [0], color=colors[i], lw=2, label=labels[i]))
                else:
                    print(f"No spike data to plot for {neuron_type}")
    else:
        print("No neural data to plot")
    
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Neuron (sampled)")
    ax1.set_title("Spike Raster Plot: Neural Activity Over Time")
    
    # Set appropriate y-axis limits
    if neural_df.empty:
        ax1.set_ylim(0, 100)  # Default range if no data
    
    # Only add legend if we have legend elements
    if legend_elements:
        ax1.legend(handles=legend_elements, loc='upper right', fontsize='small')
    ax1.grid(True, alpha=0.3)

    # Subplot 2: Bivariate Gaussian Distribution (center)
    ax2 = plt.subplot(1, 3, 2)  # Second subplot in a 1x3 grid
    
    # Use the previously generated data instead of creating new samples
    COBA_exc = np.array([[d['x'], d['y']] for d in data_COBA_exc])
    COBA_inh = np.array([[d['x'], d['y']] for d in data_COBA_inh])
    CUBA_exc = np.array([[d['x'], d['y']] for d in data_CUBA_exc])
    CUBA_inh = np.array([[d['x'], d['y']] for d in data_CUBA_inh])
    
    subdiv = 3  
    init_mask_frac = 0.0
    min_circle_ratio = .01
    random_gen = np.random.RandomState(seed=19680801)

    # Calculate vector field for quiver plot - simple example: inward spiral
    def get_vector_field(x, y):
        """
        Calculate vector field components for quiver plot based on the function_z.
        
        Parameters
        ----------
        x, y : array-like
            Coordinates
            
        Returns
        -------
        u, v : array-like
            Vector components (gradients)
        """
        # Use simplified method to calculate gradient for better performance
        # Calculate small perturbation for numerical gradient
        eps = 1e-2
        
        # Calculate gradients using forward difference (reduced computation)
        z_current = function_z(x, y)
        z_dx_plus = function_z(x + eps, y)
        z_dy_plus = function_z(x, y + eps)
        
        # Forward difference approximation of gradient
        u = (z_dx_plus - z_current) / eps
        v = (z_dy_plus - z_current) / eps
        
        # Normalize vectors for better visualization
        norm = np.sqrt(u**2 + v**2)
        # Avoid division by zero
        norm = np.where(norm == 0, 1, norm)
        u = u / norm
        v = v / norm
        
        return u, v
    
    # Get vector components for COBA excitatory points
    U_exc, V_exc = get_vector_field(COBA_exc[:, 0], COBA_exc[:, 1])
    # Plot vector field instead of scatter points with improved fluid appearance
    ax2.quiver(COBA_exc[:, 0], COBA_exc[:, 1], U_exc, V_exc, 
               color='darkred', alpha=0.7, scale=15, headwidth=3, headlength=3,
               width=0.002, angles='xy', scale_units='xy', label='COBA Excitatory', pivot='mid')
    
    # Create triangulation for COBA excitatory
    if len(COBA_exc) > subdiv:  # Need at least 3 points for triangulation
        tri_COBA_exc = Triangulation(COBA_exc[:, 0], COBA_exc[:, 1])
        ntri = tri_COBA_exc.triangles.shape[0]
        mask_COBA_exc_init = np.zeros(ntri, dtype=bool)
        if ntri > 0 and init_mask_frac > 0:
            masked_COBA_exc_tri = random_gen.randint(0, ntri, int(ntri * init_mask_frac))
            mask_COBA_exc_init[masked_COBA_exc_tri] = True
        tri_COBA_exc.set_mask(mask_COBA_exc_init)
        # Only compute flat triangle mask if we have triangles
        if ntri > 0:
            mask_COBA_exc = TriAnalyzer(tri_COBA_exc).get_flat_tri_mask(min_circle_ratio)
            tri_COBA_exc.set_mask(mask_COBA_exc)
            refiner_COBA_exc = UniformTriRefiner(tri_COBA_exc)
            # Use the function_z to compute z values for contouring
            z_COBA_exc = function_z(COBA_exc[:, 0], COBA_exc[:, 1])
            tri_refi_COBA_exc, z_refi_COBA_exc = refiner_COBA_exc.refine_field(z_COBA_exc, subdiv=subdiv+1)
            levels = np.linspace(np.min(z_refi_COBA_exc), np.max(z_refi_COBA_exc), 15)
            ax2.tricontour(tri_refi_COBA_exc, z_refi_COBA_exc, levels=levels, colors='darkred', alpha=0.9, linewidths=0.3)
            # ax2.tricontourf(tri_refi_COBA_exc, z_refi_COBA_exc, levels=levels, cmap='Reds', alpha=0.7)
    ax2.triplot(COBA_exc[:, 0], COBA_exc[:, 1], color='darkred', alpha=0.1, linewidth=0.1, markersize=0.5)
    
    # Get vector components for COBA inhibitory points
    U_inh, V_inh = get_vector_field(COBA_inh[:, 0], COBA_inh[:, 1])
    # Plot vector field instead of scatter points with improved fluid appearance
    ax2.quiver(COBA_inh[:, 0], COBA_inh[:, 1], U_inh, V_inh, 
               color='darkblue', alpha=0.7, scale=15, headwidth=3, headlength=3,
               width=0.002, angles='xy', scale_units='xy', label='COBA Inhibitory', pivot='mid')
    # Create triangulation for COBA inhibitory
    if len(COBA_inh) > 3:
        tri_COBA_inh = Triangulation(COBA_inh[:, 0], COBA_inh[:, 1])
        ntri = tri_COBA_inh.triangles.shape[0]
        mask_COBA_inh_init = np.zeros(ntri, dtype=bool)
        if ntri > 0 and init_mask_frac > 0:
            masked_COBA_inh_tri = random_gen.randint(0, ntri, int(ntri * init_mask_frac))
            mask_COBA_inh_init[masked_COBA_inh_tri] = True
        tri_COBA_inh.set_mask(mask_COBA_inh_init)
        # Only compute flat triangle mask if we have triangles
        if ntri > 0:
            mask_COBA_inh = TriAnalyzer(tri_COBA_inh).get_flat_tri_mask(min_circle_ratio)
            tri_COBA_inh.set_mask(mask_COBA_inh)
            refiner_COBA_inh = UniformTriRefiner(tri_COBA_inh)
            # Use the function_z to compute z values for contouring
            z_COBA_inh = function_z(COBA_inh[:, 0], COBA_inh[:, 1])
            tri_refi_COBA_inh, z_refi_COBA_inh = refiner_COBA_inh.refine_field(z_COBA_inh, subdiv=subdiv+2)
            levels = np.linspace(np.min(z_refi_COBA_inh), np.max(z_refi_COBA_inh), 40)
            ax2.tricontour(tri_refi_COBA_inh, z_refi_COBA_inh, levels=levels, colors='darkblue', alpha=0.9, linewidths=0.15)
            # ax2.tricontourf(tri_refi_COBA_inh, z_refi_COBA_inh, levels=levels, cmap='Blues', alpha=0.7)
    ax2.triplot(COBA_inh[:, 0], COBA_inh[:, 1], color='darkblue', alpha=0.1, linewidth=0.05, markersize=0.5)
    
    # Get vector components for CUBA excitatory points
    U_CUBA_exc, V_CUBA_exc = get_vector_field(CUBA_exc[:, 0], CUBA_exc[:, 1])
    # Plot vector field instead of scatter points with improved fluid appearance
    ax2.quiver(CUBA_exc[:, 0], CUBA_exc[:, 1], U_CUBA_exc, V_CUBA_exc, 
               color='orange', alpha=0.7, scale=15, headwidth=3, headlength=3,
               width=0.002, angles='xy', scale_units='xy', label='CUBA Excitatory', pivot='mid')
    # Create triangulation for CUBA excitatory
    if len(CUBA_exc) > 3:
        tri_CUBA_exc = Triangulation(CUBA_exc[:, 0], CUBA_exc[:, 1])
        ntri = tri_CUBA_exc.triangles.shape[0]
        mask_CUBA_exc_init = np.zeros(ntri, dtype=bool)
        if ntri > 0 and init_mask_frac > 0:
            masked_CUBA_exc_tri = random_gen.randint(0, ntri, int(ntri * init_mask_frac))
            mask_CUBA_exc_init[masked_CUBA_exc_tri] = True
        tri_CUBA_exc.set_mask(mask_CUBA_exc_init)
        # Only compute flat triangle mask if we have triangles
        if ntri > 0:
            mask_CUBA_exc = TriAnalyzer(tri_CUBA_exc).get_flat_tri_mask(min_circle_ratio)
            tri_CUBA_exc.set_mask(mask_CUBA_exc)
            refiner_CUBA_exc = UniformTriRefiner(tri_CUBA_exc)
            # Use the function_z to compute z values for contouring
            z_CUBA_exc = function_z(CUBA_exc[:, 0], CUBA_exc[:, 1])
            tri_refi_CUBA_exc, z_refi_CUBA_exc = refiner_CUBA_exc.refine_field(z_CUBA_exc, subdiv=subdiv+2)
            levels = np.linspace(np.min(z_refi_CUBA_exc), np.max(z_refi_CUBA_exc), 40)
            ax2.tricontour(tri_refi_CUBA_exc, z_refi_CUBA_exc, levels=levels, colors='orange', alpha=0.9, linewidths=0.15)
            # ax2.tricontourf(tri_refi_CUBA_exc, z_refi_CUBA_exc, levels=levels, cmap='Oranges', alpha=0.7)
    ax2.triplot(CUBA_exc[:, 0], CUBA_exc[:, 1], color='orange', alpha=0.1, linewidth=0.05, markersize=0.5)
    
    # Get vector components for CUBA inhibitory points
    U_CUBA_inh, V_CUBA_inh = get_vector_field(CUBA_inh[:, 0], CUBA_inh[:, 1])
    # Plot vector field instead of scatter points with improved fluid appearance
    ax2.quiver(CUBA_inh[:, 0], CUBA_inh[:, 1], U_CUBA_inh, V_CUBA_inh, 
               color='cyan', alpha=0.7, scale=15, headwidth=3, headlength=3,
               width=0.002, angles='xy', scale_units='xy', label='CUBA Inhibitory', pivot='mid')
    # Create triangulation for CUBA inhibitory
    if len(CUBA_inh) > 3:
        tri_CUBA_inh = Triangulation(CUBA_inh[:, 0], CUBA_inh[:, 1])
        ntri = tri_CUBA_inh.triangles.shape[0]
        mask_CUBA_inh_init = np.zeros(ntri, dtype=bool)
        if ntri > 0 and init_mask_frac > 0:
            masked_CUBA_inh_tri = random_gen.randint(0, ntri, int(ntri * init_mask_frac))
            mask_CUBA_inh_init[masked_CUBA_inh_tri] = True
        tri_CUBA_inh.set_mask(mask_CUBA_inh_init)
        # Only compute flat triangle mask if we have triangles
        if ntri > 0:
            mask_CUBA_inh = TriAnalyzer(tri_CUBA_inh).get_flat_tri_mask(min_circle_ratio)
            tri_CUBA_inh.set_mask(mask_CUBA_inh)
            refiner_CUBA_inh = UniformTriRefiner(tri_CUBA_inh)
            # Use the function_z to compute z values for contouring
            z_CUBA_inh = function_z(CUBA_inh[:, 0], CUBA_inh[:, 1])
            tri_refi_CUBA_inh, z_refi_CUBA_inh = refiner_CUBA_inh.refine_field(z_CUBA_inh, subdiv=subdiv+2)
            levels = np.linspace(np.min(z_refi_CUBA_inh), np.max(z_refi_CUBA_inh), 40)
            ax2.tricontour(tri_refi_CUBA_inh, z_refi_CUBA_inh, levels=levels, colors='cyan', alpha=0.9, linewidths=0.15)
            # ax2.tricontourf(tri_refi_CUBA_inh, z_refi_CUBA_inh, levels=levels, cmap='PuBu', alpha=0.7)
    ax2.triplot(CUBA_inh[:, 0], CUBA_inh[:, 1], color='cyan', alpha=0.1, linewidth=0.05, markersize=0.5)
    
    ax2.set_xlabel("X Coordinate")
    ax2.set_ylabel("Y Coordinate")
    ax2.set_title("Bivariate Gaussian Distribution: All Neuron Types")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Subplot 3: 3D Lorenz Attractors for COBA and CUBA (right)
    ax3 = plt.subplot(1, 3, 3, projection='3d')  # Third subplot in a 1x3 grid with 3D projection
    
    # Generate Lorenz attractor driven by neural spike data
    def lorenz_step(x, y, z, sigma=10, rho=28, beta=2.667, dt=0.01):
        """
        Compute one step of the Lorenz system.
        """
        dx = sigma * (y - x) * dt
        dy = (x * (rho - z) - y)  * dt
        dz = (x * y - beta * z) * dt
        return np.array([dx, dy, dz])
    
    # Function to generate Lorenz trajectory from neural data
    def generate_lorenz_trajectory(neural_data, attractor_type='standard'):
        if neural_data.empty:
            return [], [], []
            
        # Sort neural data by time
        neural_sorted = neural_data.sort_values('time').reset_index(drop=True)
        
        # Subsample if we have too much data
        if len(neural_sorted) > 10000:
            step = len(neural_sorted) // 10000
            neural_sorted = neural_sorted.iloc[::step].reset_index(drop=True)
        
        # Initialize Lorenz system with different initial conditions based on attractor type
        if attractor_type == 'COBA':
            x, y, z = 0.3, 0.3, 0.3
        elif attractor_type == 'CUBA':
            x, y, z = -0.5, -0.5, -0.6
        else:
            x, y, z = 0.01, 0.01, 0.01
            
        xs, ys, zs = [x], [y], [z]
        
        # Map neural data to perturbations in the Lorenz system
        current_time = 0
        for i in range(len(neural_sorted)):
            # Get neural data point
            spike_time = neural_sorted.iloc[i]['time']
            neuron_id = neural_sorted.iloc[i]['neuron_id']
            neuron_type = neural_sorted.iloc[i]['type']
            
            # Integrate from current_time to spike_time
            while current_time < spike_time:
                # Different parameters for COBA vs CUBA
                if attractor_type == 'COBA':
                    dx, dy, dz = lorenz_step(x, y, z, 20, 56, 5.334, dt=0.005)
                elif attractor_type == 'CUBA':
                    dx, dy, dz = lorenz_step(x, y, z, 15, 42, 4.005, dt=0.005)
                else:
                    dx, dy, dz = lorenz_step(x, y, z, 10, 28, 2.667, dt=0.005)
                
                # Update state with clipping to prevent overflow
                if np.isfinite(dx) and np.isfinite(dy) and np.isfinite(dz):
                    x = np.clip(x + dx, -1e3, 1e3)
                    y = np.clip(y + dy, -1e3, 1e3)
                    z = np.clip(z + dz, -1e3, 1e3)
                current_time += 0.005
                
                # Store trajectory
                xs.append(x)
                ys.append(y)
                zs.append(z)
            
            # Now at spike time, modify parameters based on neural data
            # Normalize values for use as perturbations
            time_factor = min(spike_time / 150.0, 1.0)  # Normalize to [0, 1] assuming 150ms simulation
            
            # Different parameter ranges for COBA vs CUBA
            if attractor_type == 'COBA':
                rho = 28 + 3 * time_factor  # Vary rho between 28 and 31
                sigma = 10 + 1 * (neuron_id % 50) / 50  # Vary sigma between 10 and 11
            elif attractor_type == 'CUBA':
                rho = 30 + 5 * time_factor  # Vary rho between 30 and 35
                sigma = 12 + 2 * (neuron_id % 50) / 50  # Vary sigma between 12 and 14
            else:
                rho = 28 + 5 * time_factor  # Vary rho between 28 and 33
                sigma = 10 + 2 * (neuron_id % 50) / 50  # Vary sigma between 10 and 12
            
            # Neuron type contributes to beta parameter (Rayleigh number ratio)
            type_factor = 0
            if neuron_type == 'COBA_Excitatory':
                type_factor = 0.5
            elif neuron_type == 'COBA_Inhibitory':
                type_factor = -0.1
            elif neuron_type == 'CUBA_Excitatory':
                type_factor = 0.1
            elif neuron_type == 'CUBA_Inhibitory':
                type_factor = -0.5
                
            beta = 2.667 + type_factor
            
            # Take one perturbed step
            dx, dy, dz = lorenz_step(x, y, z, sigma, rho, beta, dt=0.005)
            
            # Update state with clipping to prevent overflow
            if np.isfinite(dx) and np.isfinite(dy) and np.isfinite(dz):
                x = np.clip(x + dx, -1e3, 1e3)
                y = np.clip(y + dy, -1e3, 1e3)
                z = np.clip(z + dz, -1e3, 1e3)
            current_time += 0.005
            
            # Store trajectory
            xs.append(x)
            ys.append(y)
            zs.append(z)
        
        # Filter out any non-finite values
        coords = list(zip(xs, ys, zs))
        coords = [(x, y, z) for x, y, z in coords if np.isfinite(x) and np.isfinite(y) and np.isfinite(z)]
        if coords:
            xs, ys, zs = zip(*coords)
        else:
            xs, ys, zs = [0.1], [0.1], [0.1]
        
        return list(xs), list(ys), list(zs)
    
    # Separate neural data by benchmark type (COBA vs CUBA)
    if not neural_df.empty:
        # Filter data for COBA and CUBA
        COBA_data = neural_df[neural_df['type'].str.contains('COBA')]
        CUBA_data = neural_df[neural_df['type'].str.contains('CUBA')]
        
        # Generate and plot COBA Lorenz attractor using colormap
        COBA_xs, COBA_ys, COBA_zs = generate_lorenz_trajectory(COBA_data, 'COBA')
        if COBA_xs and COBA_ys and COBA_zs:
            # Create a color array for COBA data points
            colors_COBA = np.linspace(0, 1, len(COBA_xs))
            cmap_COBA = plt.colormaps['autumn']
            ax3.scatter(COBA_xs, COBA_ys, COBA_zs, c=colors_COBA, cmap=cmap_COBA, s=1, label='COBA')
        
        # Generate and plot CUBA Lorenz attractor using colormap
        CUBA_xs, CUBA_ys, CUBA_zs = generate_lorenz_trajectory(CUBA_data, 'CUBA')
        if CUBA_xs and CUBA_ys and CUBA_zs:
            # Create a color array for CUBA data points
            colors_CUBA = np.linspace(0, 1, len(CUBA_xs))
            cmap_CUBA = plt.colormaps['YlGnBu_r']
            ax3.scatter(CUBA_xs, CUBA_ys, CUBA_zs, c=colors_CUBA, cmap=cmap_CUBA, s=1, label='CUBA')
        
        # Set the axes limits based on both trajectories
        all_xs = list(COBA_xs) + list(CUBA_xs)
        all_ys = list(COBA_ys) + list(CUBA_ys)
        all_zs = list(COBA_zs) + list(CUBA_zs)
        
        finite_xs = [x for x in all_xs if np.isfinite(x)]
        finite_ys = [y for y in all_ys if np.isfinite(y)]
        finite_zs = [z for z in all_zs if np.isfinite(z)]
        
        if finite_xs and finite_ys and finite_zs:
            # Add some padding to the limits
            x_range = max(finite_xs) - min(finite_xs)
            y_range = max(finite_ys) - min(finite_ys)
            z_range = max(finite_zs) - min(finite_zs)
            
            padding = 0.1
            ax3.set_xlim(min(finite_xs) - padding * x_range, max(finite_xs) + padding * x_range)
            ax3.set_ylim(min(finite_ys) - padding * y_range, max(finite_ys) + padding * y_range)
            ax3.set_zlim(min(finite_zs) - padding * z_range, max(finite_zs) + padding * z_range)
        else:
            ax3.set_xlim(-1, 1)
            ax3.set_ylim(-1, 1)
            ax3.set_zlim(-1, 1)
        
        # Add legend
        ax3.legend()
        
        ax3.set_xlabel("X - Time Domain")
        ax3.set_ylabel("Y - Neuron ID Domain")
        ax3.set_zlabel("Z - Spike Train Trace")
        ax3.set_title("Lorenz Attractors: COBA vs CUBA Neural Dynamics")
    else:
        # If no neural data, show a standard Lorenz attractor
        def lorenz_transform(x, y, z, s=10, r=28, b=2.667):
            """
            Compute the derivative for the Lorenz system.
            """
            # Add clipping to prevent overflow
            x = np.clip(x, -50, 50)
            y = np.clip(y, -50, 50)
            z = np.clip(z, -50, 50)
            
            x_dot = s*(y - x)
            y_dot = r*x - y - x*z
            z_dot = x*y - b*z
            return x_dot, y_dot, z_dot
        
        # Parameters for the Lorenz system
        dt = 0.01
        steps = 50000
        
        # Initialize arrays
        xs = np.empty(steps + 1)
        ys = np.empty(steps + 1)
        zs = np.empty(steps + 1)
        
        # Set initial values
        xs[0], ys[0], zs[0] = (0.1, 0.1, 0.1)
        
        # Integrate the Lorenz equations
        for i in range(steps):
            x_dot, y_dot, z_dot = lorenz_transform(xs[i], ys[i], zs[i])
            xs[i + 1] = xs[i] + (x_dot * dt)
            ys[i + 1] = ys[i] + (y_dot * dt)
            zs[i + 1] = zs[i] + (z_dot * dt)
        
        # Plot the basic Lorenz attractor
        ax3.plot(xs, ys, zs, lw=0.8, color='blue', alpha=0.7)
        
        # Set axis limits
        ax3.set_xlim(-20, 20)
        ax3.set_ylim(-20, 20)
        ax3.set_zlim(0, 40)
        
        ax3.set_xlabel("X")
        ax3.set_ylabel("Y")
        ax3.set_zlabel("Z")
        ax3.set_title("Standard Lorenz Attractor")
    
    # Adjust layout to prevent overlap
    plt.tight_layout()
    
    # Save or show the plot
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Merged raster plot saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()
    return True

def main():
    """Main function to load data and generate plots."""
    try:
        # Base results directory
        from pynml.paths import PYNN_RESULTS_DIR
        results_base = str(PYNN_RESULTS_DIR)
        
        # Find all date directories
        date_dirs = [d for d in os.listdir(results_base) 
                    if os.path.isdir(os.path.join(results_base, d))]
        
        # Find all pickle files across all date directories
        pickle_files = []
        for date_dir in date_dirs:
            date_path = os.path.join(results_base, date_dir)
            pickle_files.extend(glob.glob(os.path.join(date_path, "*.pkl")))
            
        if not pickle_files:
            print("No pickle files found in the results directories")
            return
        
        print(f"Found {len(pickle_files)} pickle files")
        
        # Group files by network, simulator, and benchmark type
        network_files = {}
        
        for filepath in pickle_files:
            network_name, neuron_type, benchmark, simulator, timestamp = identify_network(filepath)
            print(f"Identified: {network_name}, {benchmark}, {neuron_type}, {simulator}, {timestamp} from {filepath}")
            
            if network_name and neuron_type and benchmark and simulator and timestamp:
                key = (network_name, simulator, timestamp)
                if key not in network_files:
                    network_files[key] = {}
                if benchmark not in network_files[key]:
                    network_files[key][benchmark] = {}
                if neuron_type not in network_files[key][benchmark]:
                    network_files[key][benchmark][neuron_type] = filepath
        
        print(f"Network files structure: {network_files}")
        
        # Process each network
        # Group networks by name and simulator, ignoring benchmark type for now
        network_groups = {}
        for (network_name, simulator, timestamp), benchmark_data_dict in network_files.items():
            key = (network_name, simulator)
            if key not in network_groups:
                network_groups[key] = {}
            network_groups[key][timestamp] = benchmark_data_dict

        # Process each network group (same name and simulator)
        for (network_name, simulator), timestamps_data in network_groups.items():
            # Combine all benchmark data for this network
            all_benchmark_data = {}
            
            # Go through each timestamp and collect benchmark data
            for timestamp, benchmark_data_dict in timestamps_data.items():
                for benchmark in benchmark_data_dict.keys():
                    if benchmark not in all_benchmark_data:
                        all_benchmark_data[benchmark] = {}
                    
                    files = benchmark_data_dict[benchmark]
                    exc_file = files.get('exc')
                    inh_file = files.get('inh')
                    
                    if exc_file and inh_file:
                        print(f"\nProcessing {network_name} network with {benchmark} benchmark...")
                        exc_data = load_pynn_data(exc_file)
                        inh_data = load_pynn_data(inh_file)
                        all_benchmark_data[benchmark] = {'exc': exc_data, 'inh': inh_data}
                    else:
                        missing = []
                        if not exc_file:
                            missing.append("excitatory")
                        if not inh_file:
                            missing.append("inhibitory")
                        print(f"Skipping {network_name} {benchmark} - missing {', '.join(missing)} file(s)")
            
            # Create network-specific directory for plots
            network_plot_dir = os.path.join(results_base, "network_plots", network_name)
            os.makedirs(network_plot_dir, exist_ok=True)
            
            # If we have any benchmark data, create plots
            if len(all_benchmark_data) >= 1:
                # Use COBA as main data if available, otherwise use CUBA, otherwise use first available
                main_benchmark = None
                exc_data = None
                inh_data = None
                
                if 'COBA' in all_benchmark_data:
                    main_benchmark = 'COBA'
                elif 'CUBA' in all_benchmark_data:
                    main_benchmark = 'CUBA'
                else:
                    # Use first available benchmark
                    main_benchmark = list(all_benchmark_data.keys())[0]
                
                exc_data = all_benchmark_data[main_benchmark]['exc']
                inh_data = all_benchmark_data[main_benchmark]['inh']
                
                # Get benchmark data for comparison
                COBA_data = all_benchmark_data.get('COBA')
                CUBA_data = all_benchmark_data.get('CUBA')
                
                
                # Try to plot population membrane potential (if available)
                plot_population_membrane_potential(
                    exc_data, inh_data, 
                    COBA_data, CUBA_data,
                    title=f"{network_name} Network - Population Membrane Potential",
                    save_path=os.path.join(network_plot_dir, f"{network_name}_population_voltage.png")
                )
                
                # Create separate spike rate plot
                # Use main benchmark data for base excitatory and inhibitory
                plot_separate_spike_rates(
                    exc_data, inh_data, COBA_data, CUBA_data,
                    title=f"{network_name} Network - Spike Rates",
                    save_path=os.path.join(network_plot_dir, f"{network_name}_separate_rates.png")
                )
                
                # Create merged plot with both neural raster and bivariate Gaussian
                # If we have both COBA and CUBA data, merge them in the same plot
                if COBA_data is not None and CUBA_data is not None:
                    plot_merged_raster(
                        COBA_data['exc'], COBA_data['inh'],
                        CUBA_data['exc'], CUBA_data['inh'],
                        n_samples=None,  # Use actual number of samples from the neural data
                        title=f"{network_name} Network - Neural Spike Raster and Bivariate Gaussian Data (COBA+CUBA)",
                        save_path=os.path.join(network_plot_dir, f"{network_name}_merged_raster.png")
                    )
                else:
                    # Fallback to single benchmark data
                    plot_merged_raster(
                        exc_data, inh_data,
                        n_samples=None,  # Use actual number of samples from the neural data
                        title=f"{network_name} Network - Neural Spike Raster and Bivariate Gaussian Data",
                        save_path=os.path.join(network_plot_dir, f"{network_name}_merged_raster.png")
                    )
                
                print(f"{network_name} comparison plots generated.")
        
        print("\nAll requested plots have been generated and saved in the network_plots directory.")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()