#!/usr/bin/env python3

"""
Network animation using graph-tool and matplotlib.
This script creates an animated visualization of neural networks.
"""
from errno import EEXIST
import os
import sys
import argparse
from pathlib import Path
from matplotlib import lines

os.environ["OMP_WAIT_POLICY"] = "active"
os.environ["OMP_NUM_THREADS"] = "16"
import json
import gi
gi.require_version('Gtk', '3.0')
# from gi.repository import Gtk, Gdk, GLib
from random import randint, shuffle, random
import numpy as np
from graph_tool.all import *

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.switch_backend("cairo")
import matplotlib.animation as animation
from numpy.linalg import norm
from numpy.random import *
import scipy.stats
os.environ["KERAS_BACKEND"] = "jax"
os.environ["TF_USE_LEGACY_KERAS"] = "1"
# %%
seed(42)
seed_rng(42)

# Constants for layout
step = 0.02       # move step
K = 2            # preferred edge length

# SIRS Model parameters
x = 0.004   # spontaneous outbreak probability
r = 0.4     # I->R probability
s = 0.04    # R->S probability


from network_utils import (
    state_to_rgba, draw_gradient_edge,
    exc_S, exc_I, exc_R, inh_S, inh_I, inh_R,
    cmap_S, cmap_I, cmap_R
)
S = list(cmap_S(0.5))[:4]          # inactive state - tab20c at position 0.1
I = list(cmap_I(0.5))[:4]          # Active state - coolwarm at position 0.8
R = list(cmap_R(0.5))[:4]          # Refractory state - viridis at position 0.2
from network_builder import build_network

def run_network(network_name, data_dir):
    print(f"Loading network: {network_name}")
    
    try:
        network = build_network(network_name, data_dir)
        g = network.graph
        nodes_data = network.nodes_data
        edges_data = network.edges_data
        num_nodes = network.num_nodes
        input_nodes_data = network.input_nodes_data
        input_edges_data = network.input_edges_data
        num_input_nodes = network.num_input_nodes
        node_id_to_index = network.node_id_to_index
        input_id_to_index = network.input_id_to_index
        inhibitory_nodes = network.inhibitory_nodes
        excitation_nodes = network.excitation_nodes
        inhibitory_inputs = network.inhibitory_inputs
        excitatory_inputs = network.excitatory_inputs

        # Generate layout using graph-tool
        pos = sfdp_layout(g, cooling_step=0.99, C=100, multilevel=True, R=20, gamma=1)
        
        # Adjusted parameters for smoother animation
        x = 0.001   # spontaneous outbreak probability
        r = 0.1    # I->R probability
        s = 0.01   # R->S probability

        ini_exc_state = g.new_vp("vector<double>")
        ini_inh_state = g.new_vp("vector<double>")
        curr_exc_state = g.new_vp("vector<double>")
        prev_exc_state = g.new_vp("vector<double>")
        curr_inh_state = g.new_vp("vector<double>")
        prev_inh_state = g.new_vp("vector<double>")
        newly_exc_transmited = g.new_vp("bool")
        newly_inh_transmited = g.new_vp("bool")
        exc_refractory = g.new_vp("bool")
        inh_refractory = g.new_vp("bool")

        for v in g.vertices():
            prev_exc_state[v] = ini_exc_state[v] = exc_S
            prev_inh_state[v] = ini_inh_state[v] = inh_S
            ini_exc_state[v] = exc_S
            ini_inh_state[v] = inh_S

        edges = list(g.edges()) 
        max_count = 300
        offscreen = True
        
        network_frames_dir = f"./frames/{network_name}"
        if offscreen and not os.path.exists(network_frames_dir):
            os.makedirs(network_frames_dir)
            print(f"Created network frames directory: {network_frames_dir}")
        
        count = 0
        frame_limits = None  # To store axis limits for consistent frame sizes
        all_x_positions = []
        all_y_positions = []
        
        # Create vertex index map once to use in both the main loop and visualization
        vertex_index_map = {v: i for i, v in enumerate(g.vertices())}
        
        # This function will be called repeatedly to update the vertex layout
        def update_state():
            nonlocal count, frame_limits, all_x_positions, all_y_positions, vertex_index_map
            newly_exc_transmited.a = False
            newly_inh_transmited.a = False
            exc_refractory.a = False
            inh_refractory.a = False
            
            # Count states for debugging
            exc_active_count = 0
            exc_inactive_count = 0
            exc_refractory_count = 0
            inh_active_count = 0
            inh_inactive_count = 0
            inh_refractory_count = 0
            
            # Count current states before updating
            for v in g.vertices():
                v_idx = vertex_index_map[v]
                
                # Check if this is an excitatory node (regular or input)
                is_excitatory = (v_idx in excitation_nodes) or (v_idx in excitatory_inputs)
                # Check if this is an inhibitory node (regular or input)
                is_inhibitory = (v_idx in inhibitory_nodes) or (v_idx in inhibitory_inputs)
                if is_excitatory:
                    if curr_exc_state[v] == exc_I:  # active
                        exc_active_count += 1
                        # newly_exc_transmited[v] = True
                    elif curr_exc_state[v] == exc_S:  # inactive
                        exc_inactive_count += 1
                    elif curr_exc_state[v] == exc_R:  # refractory
                        exc_refractory_count += 1
                        # exc_refractory[v] = True

                if is_inhibitory:
                    if curr_inh_state[v] == inh_I:  # active
                        inh_active_count += 1
                        # newly_inh_transmited[v] = True
                    elif curr_inh_state[v] == inh_S:  # inactive
                        inh_inactive_count += 1
                    elif curr_inh_state[v] == inh_R:  # refractory
                        inh_refractory_count += 1
                        # inh_refractory[v] = True
            print(f"Frame {count} exc_I={exc_active_count} | exc_S={exc_inactive_count} | exc_R={exc_refractory_count} inh_I={inh_active_count} | inh_S={inh_inactive_count} | inh_R={inh_refractory_count}")
            
            # Randomly make a few nodes initially infected to start the simulation
            if count == 0 and exc_active_count == 0 and inh_active_count == 0:
                # Infect a small number of random nodes to start the simulation
                vs = list(g.vertices())
                shuffle(vs)

                exc_nodes = [v for v in vs if vertex_index_map[v] in excitation_nodes]
                inh_nodes = [v for v in vs if vertex_index_map[v] in inhibitory_nodes]
                exc_input_nodes = [v for v in vs if vertex_index_map[v] in excitatory_inputs]
                inh_input_nodes = [v for v in vs if vertex_index_map[v] in inhibitory_inputs]

                num_initial_exc_infections = min(20, len(exc_nodes), len(exc_input_nodes))
                for i in range(num_initial_exc_infections):
                    if i < len(exc_nodes):
                        curr_exc_state[exc_nodes[i]] = exc_I
                        newly_exc_transmited[exc_nodes[i]] = True
                    if i < len(exc_input_nodes):
                        curr_exc_state[exc_input_nodes[i]] = exc_I
                        newly_exc_transmited[exc_input_nodes[i]] = True
                        
                # Infect inhibitory nodes
                num_initial_inh_infections = min(20, len(inh_nodes), len(inh_input_nodes))
                for i in range(num_initial_inh_infections):
                    if i < len(inh_nodes):
                        curr_inh_state[inh_nodes[i]] = inh_I
                        newly_inh_transmited[inh_input_nodes[i]] = True
                    if i < len(inh_input_nodes):
                        curr_inh_state[inh_input_nodes[i]] = inh_I
                        newly_inh_transmited[inh_input_nodes[i]] = True

            vs = list(g.vertices())
            shuffle(vs)
            for v in vs:
                v_idx = vertex_index_map[v]
                
                is_excitatory = (v_idx in excitation_nodes) or (v_idx in excitatory_inputs)
                is_inhibitory = (v_idx in inhibitory_nodes) or (v_idx in inhibitory_inputs)
                
                # Update excitatory neuron states
                if is_excitatory:
                    if curr_exc_state[v] == exc_I:  # active
                        if random() < r:
                            curr_exc_state[v] = exc_R
                    elif curr_exc_state[v] == exc_S:  # inactive
                        if random() < x:
                            curr_exc_state[v] = exc_I
                            newly_exc_transmited[v] = True
                        else:
                            ns = list(v.out_neighbors())
                            if len(ns) > 0:
                                w = ns[randint(0, len(ns))]  # choose a random neighbor
                                if curr_exc_state[w] == exc_I : 
                                    curr_exc_state[v] = exc_I
                                    newly_exc_transmited[v] = True
                    elif random() < s:
                        curr_exc_state[v] = exc_S
                    if curr_exc_state[v] == exc_R:  # Refractory
                        exc_refractory[v] = True

                # g.set_vertex_filter(exc_refractory.t(lambda x: x))
                
                if is_inhibitory:
                    if curr_inh_state[v] == inh_I:  # active
                        if random() < r:
                            curr_inh_state[v] = inh_R
                    elif curr_inh_state[v] == inh_S:  # inactive
                        if random() < x:
                            curr_inh_state[v] = inh_I
                        else:
                            ns = list(v.out_neighbors())
                            if len(ns) > 0:
                                w = ns[randint(0, len(ns))]  # choose a random neighbor
                                if curr_inh_state[w] == inh_I:  
                                    curr_inh_state[v] = inh_I
                                    newly_inh_transmited[v] = True
                    elif random() < s:
                        curr_inh_state[v] = inh_S
                    if curr_inh_state[v] == inh_R:  # Refractory
                        inh_refractory[v] = True
            
                # g.set_vertex_filter(inh_refractory.t(lambda x: x))

            # Save frame as PNG
            if offscreen:
                # Save every 5th frame for better performance
                if count % 5 != 0 and count != max_count - 1:
                    # Just increment counter and continue without saving
                    count += 1
                    # Store current states as previous states
                    for v in g.vertices():
                        prev_exc_state[v] = curr_exc_state[v]
                        prev_inh_state[v] = curr_inh_state[v]
                    return True
                
                # Save frame as PNG file
                try:
                    # Create a matplotlib figure for this frame with even dimensions
                    fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=250)
                    fig.patch.set_facecolor('white')  # Set figure background to white
                    
                    # Extract positions for plotting
                    x_pos = [pos[v][0] for v in g.vertices()]
                    y_pos = [pos[v][1] for v in g.vertices()]
                    
                    # Interpolate colors for smoother transition
                    colors = []
                    sizes = []
                    
                    for v in g.vertices():
                        v_idx = vertex_index_map[v]
                        deg = v.out_degree() + v.in_degree()
                        is_excitatory = (v_idx in excitation_nodes) or (v_idx in excitatory_inputs)
                        is_inhibitory = (v_idx in inhibitory_nodes) or (v_idx in inhibitory_inputs)
                        
                        if is_excitatory:
                            exc_state = ini_exc_state[v]
                            colors.append(state_to_rgba(exc_state))
                            sizes.append(15 + deg * 2.5)
                        elif is_inhibitory:  
                            inh_state = ini_inh_state[v]
                            colors.append(state_to_rgba(inh_state))
                            sizes.append(10 + deg * 1.5)
                    
                    # sizes = np.random.uniform(2, 6, len(x_pos))
                    # Plot vertices with interpolated colors
                    ax.scatter(x_pos, y_pos, c=colors, s=sizes, alpha=0.9, edgecolors='white', linewidth=0.5)

                    # Draw halos around active vertices for better visibility
                    exc_active_x_pos, exc_active_y_pos = [], []
                    inh_active_x_pos, inh_active_y_pos = [], []
                    exc_active_colors, exc_active_sizes = [], []
                    inh_active_colors, inh_active_sizes = [], []

                    for v in g.vertices():
                        deg = v.out_degree() + v.in_degree()
                        if curr_exc_state[v] == exc_I:  # If vertex is active (infected)
                            exc_active_x_pos.append(pos[v][0])
                            exc_active_y_pos.append(pos[v][1])
                            exc_active_colors.append(state_to_rgba(curr_exc_state[v]))
                            exc_active_sizes.append(35 + deg * 2.5)
                        elif curr_inh_state[v] == inh_I:  # If vertex is active (infected)
                            inh_active_x_pos.append(pos[v][0])
                            inh_active_y_pos.append(pos[v][1])
                            inh_active_colors.append(state_to_rgba(curr_inh_state[v]))
                            inh_active_sizes.append(20 + deg * 1.5)
                    if exc_active_x_pos:
                        ax.scatter(exc_active_x_pos, exc_active_y_pos, c=exc_active_colors, label='Active Excitatory (I)',
                                   s=exc_active_sizes, alpha=0.9, edgecolors='white', linewidth=0.5, zorder=3
                                   )
                    elif inh_active_x_pos:
                        ax.scatter(inh_active_x_pos, inh_active_y_pos, c=inh_active_colors, label='Active Inhibitory (I)',
                                   s=inh_active_sizes, alpha=0.9, edgecolors='white', linewidth=0.5, zorder=3
                                   )

                    exc_inactive_x_pos, exc_inactive_y_pos = [], []
                    inh_inactive_x_pos, inh_inactive_y_pos = [], []
                    exc_inactive_colors, exc_inactive_sizes = [], []
                    inh_inactive_colors, inh_inactive_sizes = [], []
                    for v in g.vertices():
                        deg = v.out_degree() + v.in_degree()
                        if curr_exc_state[v] == exc_S:  # If vertex is inactive
                            exc_inactive_x_pos.append(pos[v][0])
                            exc_inactive_y_pos.append(pos[v][1])
                            exc_inactive_colors.append(state_to_rgba(curr_exc_state[v]))
                            exc_inactive_sizes.append(5 + deg * 1.5)
                        elif curr_inh_state[v] == inh_S:  # If vertex is inactive
                            inh_inactive_x_pos.append(pos[v][0])
                            inh_inactive_y_pos.append(pos[v][1])
                            inh_inactive_colors.append(state_to_rgba(curr_inh_state[v]))
                            inh_inactive_sizes.append(3 + deg * 0.5)
                    if exc_inactive_x_pos:
                        ax.scatter(exc_inactive_x_pos, exc_inactive_y_pos, c=exc_inactive_colors, label='Inactive Excitatory (S)', 
                                   s=exc_inactive_sizes, alpha=0.5, edgecolors='white', linewidth=0.5, zorder=1
                                   )
                    elif inh_inactive_x_pos:
                        ax.scatter(inh_inactive_x_pos, inh_inactive_y_pos, c=inh_inactive_colors, label='Inactive Inhibitory (S)', 
                                   s=inh_inactive_sizes, alpha=0.5, edgecolors='white', linewidth=0.5, zorder=1
                                   )

                    exc_refractory_x_pos, exc_refractory_y_pos = [], []
                    inh_refractory_x_pos, inh_refractory_y_pos = [], []
                    exc_refrac_colors, exc_refrac_sizes = [], []
                    inh_refrac_colors, inh_refrac_sizes = [], []
                    for v in g.vertices():
                        deg = v.out_degree() + v.in_degree()
                        if curr_exc_state[v] == exc_R:
                            exc_refractory_x_pos.append(pos[v][0])
                            exc_refractory_y_pos.append(pos[v][1])
                            exc_refrac_colors.append(state_to_rgba(curr_exc_state[v]))
                            exc_refrac_sizes.append(12 + deg * 1.5)
                        elif curr_inh_state[v] == inh_R:
                            inh_refractory_x_pos.append(pos[v][0])
                            inh_refractory_y_pos.append(pos[v][1])
                            inh_refrac_colors.append(state_to_rgba(curr_inh_state[v]))
                            inh_refrac_sizes.append(8 + deg * 1.2)
                    if exc_refractory_x_pos:
                        ax.scatter(exc_refractory_x_pos, exc_refractory_y_pos, c=exc_refrac_colors, label='Rerafractory Excitatory (R)', 
                                   s=exc_refrac_sizes, alpha=0.7, edgecolors='white', linewidth=0.5, zorder=2
                                   )
                    elif inh_refractory_x_pos:
                        ax.scatter(inh_refractory_x_pos, inh_refractory_y_pos, c=inh_refrac_colors, label='Rerafractory Inhibitory (R)', 
                                   s=inh_refrac_sizes, alpha=0.7, edgecolors='white', linewidth=0.5, zorder=2
                                   )
                    ax.set_facecolor('white')  # Set axes background to white
                    
                    # Plot edges
                    edges_list = list(g.edges())
                    # Subsample edges for faster plotting - only plot every Nth edge
                    subsample_rate = max(1, len(edges_list) // 5000000)  # the more edges the delicate
                    plotted_ee = plotted_ei = plotted_ie = plotted_ii = 0
                    
                    # Draw edges with varying properties based on node states
                    for i, (src, dst) in enumerate(edges_list):
                        if i % subsample_rate != 0:
                            continue
                        x_coords = [pos[src][0], pos[dst][0]]
                        y_coords = [pos[src][1], pos[dst][1]]
                        src_e_state = curr_exc_state[src]
                        dst_e_state = curr_exc_state[dst]
                        src_i_state = curr_inh_state[src]
                        dst_i_state = curr_inh_state[dst]
                        if src_e_state == exc_I or dst_e_state == exc_I:
                            # ax.plot(x_coords, y_coords, exc_active_colors[0], alpha=1.0, linewidth=1.0, linestyle='-', zorder=3)
                            draw_gradient_edge(
                                                ax,
                                                (pos[src][0], pos[src][1]),
                                                (pos[dst][0], pos[dst][1]),
                                                c0=exc_active_colors[0],    # source (inhibitory)
                                                c1=exc_active_colors[-1],      # destination (excitatory)
                                                alpha=0.8,
                                                linewidth=1.2,
                                                linestyle='-.',
                                            )
                        elif src_e_state == exc_R or dst_e_state == exc_R:  
                            # ax.plot(x_coords, y_coords, exc_refrac_colors[0],  alpha=0.7, linewidth=0.7, linestyle='--', zorder=2)
                            draw_gradient_edge(
                                                ax,
                                                (pos[src][0], pos[src][1]),
                                                (pos[dst][0], pos[dst][1]),
                                                c0=exc_refrac_colors[0],    # source (inhibitory)
                                                c1=exc_refrac_colors[-1],      # destination (excitatory)
                                                alpha=0.8,
                                                linewidth=1.2,
                                                linestyle='-.',
                                            )
                        elif src_e_state == exc_S or dst_e_state == exc_S:
                            # ax.plot(x_coords, y_coords,  exc_inactive_colors[0], alpha=0.5, linewidth=0.5, linestyle=':', zorder=1)
                            draw_gradient_edge(
                                                ax,
                                                (pos[src][0], pos[src][1]),
                                                (pos[dst][0], pos[dst][1]),
                                                c0=exc_inactive_colors[0],    # source (inhibitory)
                                                c1=exc_inactive_colors[-1],      # destination (excitatory)
                                                alpha=0.8,
                                                linewidth=1.2,
                                                linestyle='-.',
                                            )
                        plotted_ee += 1

                        if src_i_state == inh_I or dst_i_state == inh_I:
                            # ax.plot(x_coords, y_coords,  inh_active_colors[0], alpha=1.0, linewidth=1.0, linestyle='-', zorder=3)
                            draw_gradient_edge(
                                                ax,
                                                (pos[src][0], pos[src][1]),
                                                (pos[dst][0], pos[dst][1]),
                                                c0=inh_active_colors[0],    # source (inhibitory)
                                                c1=inh_active_colors[-1],      # destination (excitatory)
                                                alpha=0.8,
                                                linewidth=1.2,
                                                linestyle='-.',
                                            )
                        elif src_i_state == inh_R or dst_i_state == inh_R:
                            # ax.plot(x_coords, y_coords, inh_refrac_colors[0], alpha=0.7, linewidth=0.7, linestyle='--', zorder=2)
                            draw_gradient_edge(
                                                ax,
                                                (pos[src][0], pos[src][1]),
                                                (pos[dst][0], pos[dst][1]),
                                                c0=inh_refrac_colors[0],    # source (inhibitory)
                                                c1=inh_refrac_colors[-1],      # destination (excitatory)
                                                alpha=0.8,
                                                linewidth=1.2,
                                                linestyle='-.',
                                            )
                        elif src_i_state == inh_S or dst_i_state == inh_S:
                            # ax.plot(x_coords, y_coords, inh_inactive_colors[0], alpha=0.5, linewidth=0.5, linestyle=':', zorder=1)
                            draw_gradient_edge(
                                                ax,
                                                (pos[src][0], pos[src][1]),
                                                (pos[dst][0], pos[dst][1]),
                                                c0=inh_inactive_colors[0],    # source (inhibitory)
                                                c1=inh_inactive_colors[-1],      # destination (excitatory)
                                                alpha=0.8,
                                                linewidth=1.2,
                                                linestyle='-.',
                                            )
                        plotted_ii += 1

                        
                        if src_e_state == exc_I or dst_i_state == inh_I:
                            # ax.plot(x_coords, y_coords, exc_active_colors[0],  alpha=1.0, linewidth=1.0, linestyle='-', zorder=3)
                            draw_gradient_edge(
                                                ax,
                                                (pos[src][0], pos[src][1]),
                                                (pos[dst][0], pos[dst][1]),
                                                c0=exc_active_colors[0],    # source (inhibitory)
                                                c1=exc_active_colors[-1],      # destination (excitatory)
                                                alpha=0.8,
                                                linewidth=1.2,
                                                linestyle='-.',
                                            )
                        elif curr_exc_state[src] == exc_R or curr_inh_state[dst] == inh_R:
                            # ax.plot(x_coords, y_coords, exc_refrac_colors[0], alpha=0.7, linewidth=0.7, linestyle='--', zorder=2)
                            draw_gradient_edge(
                                                ax,
                                                (pos[src][0], pos[src][1]),
                                                (pos[dst][0], pos[dst][1]),
                                                c0=exc_refrac_colors[0],    # source (inhibitory)
                                                c1=exc_refrac_colors[-1],      # destination (excitatory)
                                                alpha=0.8,
                                                linewidth=1.2,
                                                linestyle='-.',
                                            )

                        elif curr_exc_state[src] == exc_S or curr_inh_state[dst] == inh_S:
                            # ax.plot(x_coords, y_coords, exc_inactive_colors[0], alpha=0.5, linewidth=0.5, linestyle=':', zorder=1)
                            draw_gradient_edge(
                                                ax,
                                                (pos[src][0], pos[src][1]),
                                                (pos[dst][0], pos[dst][1]),
                                                c0=exc_inactive_colors[0],    # source (inhibitory)
                                                c1=exc_inactive_colors[-1],      # destination (excitatory)
                                                alpha=0.8,
                                                linewidth=1.2,
                                                linestyle='-.',
                                            )

                        plotted_ei += 1

                        if curr_inh_state[src] == inh_I or curr_exc_state[dst] == exc_I:
                            # ax.plot(x_coords, y_coords, inh_active_colors[0],  alpha=1.0, linewidth=1.0, linestyle='-', zorder=3)
                            draw_gradient_edge(
                                                ax,
                                                (pos[src][0], pos[src][1]),
                                                (pos[dst][0], pos[dst][1]),
                                                c0=inh_active_colors[0],    # source (inhibitory)
                                                c1=inh_active_colors[-1],      # destination (excitatory)
                                                alpha=0.8,
                                                linewidth=1.2,
                                                linestyle='-.',
                                            )
                        elif curr_exc_state[src] == inh_R or curr_exc_state[dst] == exc_R:
                            # ax.plot(x_coords, y_coords,  inh_refrac_colors[0],  alpha=0.7, linewidth=0.7, linestyle='--', zorder=2)
                            draw_gradient_edge(
                                                ax,
                                                (pos[src][0], pos[src][1]),
                                                (pos[dst][0], pos[dst][1]),
                                                c0=inh_refrac_colors[0],    # source (inhibitory)
                                                c1=inh_refrac_colors[-1],      # destination (excitatory)
                                                alpha=0.8,
                                                linewidth=1.2,
                                                linestyle='-.',
                                            )

                        elif curr_exc_state[src] == inh_S or curr_exc_state[dst] == exc_S:
                            # ax.plot(x_coords, y_coords, exc_inactive_colors[0],  alpha=0.5, linewidth=0.5, linestyle=':', zorder=1)
                            draw_gradient_edge(
                                                ax,
                                                (pos[src][0], pos[src][1]),
                                                (pos[dst][0], pos[dst][1]),
                                                c0=exc_inactive_colors[0],    # source (inhibitory)
                                                c1=exc_inactive_colors[-1],      # destination (excitatory)
                                                alpha=0.8,
                                                linewidth=1.2,
                                                linestyle='-.',
                                            )

                        plotted_ie += 1
                    ax.set_title(f'{network_name} S->I->R->S epidemic model: Frame {count}\n'
                                 f' exc_I={exc_active_count} | exc_S={exc_inactive_count} | exc_R={exc_refractory_count}\n'
                                 f' inh_I={inh_active_count} | inh_S={inh_inactive_count} | inh_R={inh_refractory_count}'
                                 f' ee={plotted_ee} | ii={plotted_ii} | ei={plotted_ei} | ie={plotted_ie}'
                                 )
                    ax.set_aspect('equal')
                    ax.legend(loc="upper right", fontsize=8, framealpha=0.8, ncol=2)
                    
                    # Set fixed axis limits to ensure consistent frame sizes
                    if len(all_x_positions) > 0 and len(all_y_positions) > 0:
                        x_min, x_max = min(all_x_positions), max(all_x_positions)
                        y_min, y_max = min(all_y_positions), max(all_y_positions)
                        x_range = x_max - x_min
                        y_range = y_max - y_min
                        
                        # Add fixed padding around the network
                        padding = 0.1
                        padding_x = x_range * padding
                        padding_y = y_range * padding
                        # Store limits for future frames
                        frame_limits = (x_min - padding_x, x_max + padding_x, y_min - padding_y, y_max + padding_y)
                    
                    # Apply consistent axis limits for all frames
                    if frame_limits is not None:
                        ax.set_xlim(frame_limits[0], frame_limits[1])
                        ax.set_ylim(frame_limits[2], frame_limits[3])
                    
                    # Save frame as PNG file with even dimensions
                    plt.savefig(f'{network_frames_dir}/frame_{count:04d}.png', dpi=250, bbox_inches='tight', facecolor='white')
                    plt.close(fig)
                    
                    print(f"Saved frame {count}")
                except Exception as e:
                    print(f"Error saving frame {count}: {e}")
                    import traceback
                    traceback.print_exc()
            
            # Store current states as previous states
            for v in g.vertices():
                prev_exc_state[v] = curr_exc_state[v]
                prev_inh_state[v] = curr_inh_state[v]
            
            # Increment the counter
            count += 1
            
            # Stop after a reasonable number of frames to avoid infinite loop
            if count >= max_count:
                print("Reached frame limit, stopping animation")
                return False

            # We need to return True so that the function will be called again
            return True
        
        print("Starting animation loop...")
        # Generate frames one by one
        while update_state():
            pass
            
        print("Animation finished")
        
        # Provide instructions for combining frames
        if offscreen:
            print(f"\nFrames saved to {network_frames_dir}/ directory")
            print("\nTo combine frames into a video, you can use ffmpeg:")
            print(f"ffmpeg -framerate 10 -pattern_type glob -i '{network_frames_dir}/frame_*.png' -vf 'scale=trunc(iw/2)*2:trunc(ih/2)*2' -c:v libx264 -pix_fmt yuv420p {network_name}_state_adv.mp4")
            print("\nAlternatively, you can create an animated GIF using ImageMagick:")
            print(f"convert -delay 5 {network_frames_dir}/*.png {network_name}_state_adv.gif")
            print("\nOr create an animated GIF with optimization:")
            print(f"convert -delay 5 -loop 0 {network_frames_dir}/*.png -scale 800x800 -coalesce -fuzz 5% -layers Optimize {network_name}_state_adv.gif")
            print("\nThis will create an animated GIF from the saved frames.")
            print("\nTo run without saving frames, use: python gt_state_ani_adv.py no_offscreen")
        else:
            print("\nRunning without saving frames.")
            print("To save frames, run without arguments: python gt_state_ani_adv.py")
        
    except FileNotFoundError as e:
        print(f"Error: Could not find required files: {e}")
        print("Make sure the gt/params directory contains the required files.")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(description="Animate every graph-tool network found under gt/params.")
    parser.add_argument("--params-root", type=Path, default=Path(__file__).resolve().parent.parent / "gt" / "params")
    parser.add_argument("--no-offscreen", action="store_true")
    parser.add_argument("networks", nargs="*", help="Optional network names; omit to run all discovered networks.")
    args = parser.parse_args()
    if args.no_offscreen:
        sys.argv.append("no_offscreen")

    params_root = args.params_root.expanduser().resolve()
    params_files = sorted(params_root.rglob("*_gt_params.json"))
    if not params_files:
        print("No network parameter files found under", params_root)
        return
    selected = set(args.networks)
    for params_file in params_files:
        network_name = params_file.name.removesuffix("_gt_params.json")
        if not selected or network_name in selected:
            run_network(network_name, str(params_file.parent))


if __name__ == "__main__":
    main()