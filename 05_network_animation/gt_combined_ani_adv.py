#!/usr/bin/env python3

"""
Combined Network animation using graph-tool and matplotlib.
This script creates an animated visualization of neural networks showing both
dynamic network topology changes and node state transitions.
"""
import os
from platform import node
import argparse
from pathlib import Path
os.environ["OMP_WAIT_POLICY"] = "active"
os.environ["OMP_NUM_THREADS"] = "12"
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
from numpy.linalg import norm
from numpy.random import *
import graph_tool.generation as gt
import scipy.stats
import csv
import sys
import logging

# %%
seed(42)
seed_rng(42)

# Constants for layout
step = 0.005       # move step
K = 0.5            # preferred edge length

# SIRS Model parameters
x = 0.004   # spontaneous outbreak probability
r = 0.4     # I->R probability
s = 0.04    # R->S probability

from network_utils import (
    draw_gradient_edge, state_to_rgba,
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
        pos = sfdp_layout(g, K=K, cooling_step=0.99, C=100, multilevel=True, R=20, gamma=1)      
        # Initialize SIRS state properties
        ini_exc_state = g.new_vp("vector<double>")
        ini_inh_state = g.new_vp("vector<double>")
        curr_exc_state = g.new_vp("vector<double>")
        prev_exc_state = g.new_vp("vector<double>")
        newly_exc_transmited = g.new_vp("bool")
        exc_refractory = g.new_vp("bool")
        
        curr_inh_state = g.new_vp("vector<double>")
        prev_inh_state = g.new_vp("vector<double>")
        newly_inh_transmited = g.new_vp("bool")
        inh_refractory = g.new_vp("bool")
        
        for v in g.vertices():
            prev_exc_state[v] = ini_exc_state[v] = exc_S
            prev_inh_state[v] = ini_inh_state[v] = inh_S
            curr_exc_state[v] = exc_S 
            curr_inh_state[v] = inh_S
        # List of edges for dynamic rewiring
        edges = list(g.edges())
        
        offscreen = True
        max_count = 300
        
        network_frames_dir = f"./frames/{network_name}"
        if offscreen and not os.path.exists(network_frames_dir):
            os.makedirs(network_frames_dir)
            print(f"Created network frames directory: {network_frames_dir}")
        
        # Counter for animation frames
        count = 0
        
        # Track global min/max positions for consistent view across all frames
        all_x_positions = []
        all_y_positions = []
        vertex_index_map = {v: i for i, v in enumerate(g.vertices())}
        edge_index_map = {e: i for i, e in enumerate(g.edges())}
        
        # This function will be called repeatedly to update the vertex layout and states
        def update_state():
            nonlocal count, all_x_positions, all_y_positions, vertex_index_map, edge_index_map
            # Reset properties
            newly_exc_transmited.a = False
            newly_inh_transmited.a = False
            exc_refractory.a = False
            inh_refractory.a = False
            # Count states for debugging
            exc_inactive_count = 0
            exc_active_count = 0
            exc_refractory_count = 0
            inh_inactive_count = 0
            inh_active_count = 0
            inh_refractory_count = 0
            
            # Count current states before updating
            for v in g.vertices():
                v_idx = vertex_index_map[v]
                
                # Check if this is an excitatory node (regular or input)
                is_excitatory = (v_idx in excitation_nodes) or (v_idx in excitatory_inputs)
                # Check if this is an inhibitory node (regular or input)
                is_inhibitory = (v_idx in inhibitory_nodes) or (v_idx in inhibitory_inputs)
                
                if is_excitatory:
                    if curr_exc_state[v] == exc_S:    # exc Inactive
                        exc_inactive_count += 1
                    elif curr_exc_state[v] == exc_I:  # exc Active
                        exc_active_count += 1
                        newly_exc_transmited[v] = True
                    elif curr_exc_state[v] == exc_R:  # exc Refractory
                        exc_refractory_count += 1
                
                if is_inhibitory:
                    if curr_inh_state[v] == inh_S:    # inh Inactive
                        inh_inactive_count += 1
                    elif curr_inh_state[v] == inh_I:  # inh Active
                        inh_active_count += 1
                        newly_inh_transmited[v] = True
                    elif curr_inh_state[v] == inh_R:  # inh Refractory
                        inh_refractory_count += 1
            
            print(f"Frame {count}: exc_S={exc_inactive_count} | exc_I={exc_active_count} | exc_R={exc_refractory_count} | inh_S={inh_inactive_count} | inh_I={inh_active_count} | inh_R={inh_refractory_count}")
            
            if count == 0 and exc_active_count == 0 and inh_active_count == 0:
                vs = list(g.vertices())
                shuffle(vs)
                
                # Separate nodes by type
                exc_nodes = [v for v in vs if vertex_index_map[v] in excitation_nodes]
                inh_nodes = [v for v in vs if vertex_index_map[v] in inhibitory_nodes]
                exc_input_nodes = [v for v in vs if vertex_index_map[v] in excitatory_inputs]
                inh_input_nodes = [v for v in vs if vertex_index_map[v] in inhibitory_inputs]

                # Activate excitatory nodes
                num_initial_exc_infections = min(20, len(exc_nodes), len(exc_input_nodes))
                for i in range(num_initial_exc_infections):
                    if i < len(exc_nodes):
                        curr_exc_state[exc_nodes[i]] = exc_I
                        newly_exc_transmited[exc_nodes[i]] = True
                    if i < len(exc_input_nodes):
                        curr_exc_state[exc_input_nodes[i]] = exc_I
                        newly_exc_transmited[exc_input_nodes[i]] = True

                # Activate inhibitory nodes
                num_initial_inh_infections = min(20, len(inh_nodes), len(inh_input_nodes))
                for i in range(num_initial_inh_infections):
                    if i < len(inh_nodes):
                        curr_inh_state[inh_nodes[i]] = inh_I
                        newly_inh_transmited[inh_nodes[i]] = True
                    if i < len(inh_input_nodes):
                        curr_inh_state[inh_input_nodes[i]] = inh_I
                        newly_inh_transmited[inh_input_nodes[i]] = True
                    
            # Update node states (SIRS model)
            vs = list(g.vertices())
            shuffle(vs)
            for v in vs:
                v_idx = vertex_index_map[v]
                
                is_excitatory = (v_idx in excitation_nodes) or (v_idx in excitatory_inputs)
                is_inhibitory = (v_idx in inhibitory_nodes) or (v_idx in inhibitory_inputs)
                
                # Update excitatory neuron states
                if is_excitatory:
                    if curr_exc_state[v] == exc_I:  # Active
                        if random() < r:
                            curr_exc_state[v] = exc_R
                    elif curr_exc_state[v] == exc_S:  # inactive
                        if random() < x:
                            curr_exc_state[v] = exc_I
                        else:
                            ns = list(v.out_neighbors())
                            if len(ns) > 0:
                                w = ns[randint(0, len(ns))]  # choose a random neighbor
                                if curr_exc_state[w] == exc_S and random() < 0.5:  # Activateion probability
                                    curr_exc_state[v] = exc_I
                                    newly_exc_transmited[v] = True
                                elif curr_exc_state[w] == exc_S and random() > 0.5:
                                    curr_exc_state[v] = exc_I
                                    newly_exc_transmited[v] = True
                    elif random() < s:  # Recover probability
                        curr_exc_state[v] = exc_S
                    if curr_exc_state[v] == exc_R:  # Refractory
                        exc_refractory[v] = True
                    
                
                # Update inhibitory neuron states
                if is_inhibitory:
                    if curr_inh_state[v] == inh_I:  # Active
                        if random() < r:
                            curr_inh_state[v] = inh_R
                    elif curr_inh_state[v] == inh_S:  # inactive
                        if random() < x:
                            curr_inh_state[v] = inh_I
                        else:
                            ns = list(v.out_neighbors())
                            if len(ns) > 0:
                                w = ns[randint(0, len(ns))]  
                                if curr_inh_state[w] == inh_I and random() < 0.5:  
                                    curr_inh_state[v] = inh_I
                                    newly_inh_transmited[v] = True
                                elif curr_inh_state[w] == inh_I and random() > 0.5:
                                    curr_inh_state[v] = inh_I
                                    newly_inh_transmited[v] = True
                    elif random() < s:
                        curr_inh_state[v] = inh_S
                    if curr_inh_state[v] == inh_R:  # Refractory
                        inh_refractory[v] = True
                        
            # Perform one iteration of the layout step, starting from the previous positions
            sfdp_layout(g, pos=pos, K=K, init_step=step, max_iter=1)

            # Only perform edge rewiring if there are edges in the graph
            if len(edges) > 0 and count % 2 == 0:  # Rewire every 2nd frame for better performance
                edge_indices = [randint(0, len(edges)-1) for _ in range(min(1000, len(edges)))]  # Reduced from 20

                for edge_index in edge_indices:  # rewiring iterations for performance
                    if edge_index < len(edges):  # Bounds check
                        edge_index = randint(0, len(edges))
                        e = list(edges[edge_index])
                        shuffle(e)
                        s1, t1 = e

                        t2 = g.vertex(randint(0, g.num_vertices()))

                        if (norm(pos[s1].a - pos[t2].a) <= norm(pos[s1].a - pos[t1].a) and
                            s1 != t2 and                      # no self-loops
                            t1.out_degree() > 0 and            
                            t2 not in s1.out_neighbors()):    # no parallel edges

                            g.remove_edge(edges[edge_index])
                            edges[edge_index] = g.add_edge(s1, t2)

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
                    fig, ax = plt.subplots(1, 1, figsize=(12, 12), dpi=200)
                    x_pos = [pos[v][0] for v in g.vertices()]
                    y_pos = [pos[v][1] for v in g.vertices()]
                    
                    exc_s_nodes_x, exc_s_nodes_y = [], []  # Susceptible/Inactive
                    exc_i_nodes_x, exc_i_nodes_y = [], []  # Infected/Active
                    exc_r_nodes_x, exc_r_nodes_y = [], []  # Recovered/Refractory
                    inh_s_nodes_x, inh_s_nodes_y = [], []  # Susceptible/Inactive
                    inh_i_nodes_x, inh_i_nodes_y = [], []  # Infected/Active
                    inh_r_nodes_x, inh_r_nodes_y = [], []  # Recovered/Refractory
                    
                    exc_s_sizes, exc_i_sizes, exc_r_sizes = [], [], []
                    inh_s_sizes, inh_i_sizes, inh_r_sizes = [], [], []
                    exc_s_colors, exc_i_colors, exc_r_colors = [], [], []
                    inh_s_colors, inh_i_colors, inh_r_colors = [], [], []
                    
                    for v in g.vertices():
                        v_idx = vertex_index_map[v]
                        deg = v.out_degree() + v.in_degree()
                        is_excitatory = (v_idx in excitation_nodes) or (v_idx in excitatory_inputs)
                        is_inhibitory = (v_idx in inhibitory_nodes) or (v_idx in inhibitory_inputs)
                        if is_excitatory:
                            exc_state = curr_exc_state[v]
                            if exc_state == exc_I:  # Active/Infected - red
                                exc_i_nodes_x.append(pos[v][0])
                                exc_i_nodes_y.append(pos[v][1])
                                exc_i_sizes.append(35 + deg * 2.5)
                                exc_i_colors.append(state_to_rgba(curr_exc_state[v]))
                            elif exc_state == exc_R:  # Refractory/Recovered - yellow
                                exc_r_nodes_x.append(pos[v][0])
                                exc_r_nodes_y.append(pos[v][1])
                                exc_r_sizes.append(20 + deg * 1.5)
                                exc_r_colors.append(state_to_rgba(curr_exc_state[v]))
                            else:  # Susceptible/Inactive 
                                exc_s_nodes_x.append(pos[v][0])
                                exc_s_nodes_y.append(pos[v][1])
                                exc_s_sizes.append(5 + deg * 2)
                                exc_s_colors.append(state_to_rgba(curr_exc_state[v]))
                        elif is_inhibitory:
                            inh_state = curr_inh_state[v]
                            if inh_state == inh_I:  # Active/Infected 
                                inh_i_nodes_x.append(pos[v][0])
                                inh_i_nodes_y.append(pos[v][1])
                                inh_i_sizes.append(35 + deg * 2.5)
                                inh_i_colors.append(state_to_rgba(curr_inh_state[v]))
                            elif inh_state == inh_R:  # Refractory/Recovered 
                                inh_r_nodes_x.append(pos[v][0])
                                inh_r_nodes_y.append(pos[v][1])
                                inh_r_sizes.append(20 + deg * 1.5)
                                inh_r_colors.append(state_to_rgba(curr_inh_state[v]))
                            else:  # Susceptible/Inactive - 
                                inh_s_nodes_x.append(pos[v][0])
                                inh_s_nodes_y.append(pos[v][1])
                                inh_s_sizes.append(5 + deg * 2)
                                inh_s_colors.append(state_to_rgba(curr_inh_state[v]))
                    # Plot nodes by state with distinct visual properties
                    if len(exc_i_nodes_x) > 0:
                        ax.scatter(exc_i_nodes_x, exc_i_nodes_y, c=exc_i_colors, 
                                   s=exc_i_sizes, alpha=0.5, edgecolors='white', linewidth=0.5, label='Active Excitatory (I)')
                    if len(exc_r_nodes_x) > 0:
                        ax.scatter(exc_r_nodes_x, exc_r_nodes_y, c=exc_r_colors,  
                                   s=exc_r_sizes, alpha=0.3, edgecolors='white', linewidth=0.3, label='Rerafractory Excitatory (R)')
                    if len(exc_s_nodes_x) > 0:
                        ax.scatter(exc_s_nodes_x, exc_s_nodes_y, c=exc_s_colors,  
                                   s=exc_s_sizes, alpha=0.1, edgecolors='white', linewidth=0.1, label='Inactive Excitatory (S)')
                    
                    if len(inh_i_nodes_x) > 0:
                        ax.scatter(inh_i_nodes_x, inh_i_nodes_y, c=inh_i_colors,  
                                   s=inh_i_sizes, alpha=0.5, edgecolors='white', linewidth=0.5, label='Active Inhibitory (I)')
                    if len(inh_r_nodes_x) > 0:
                        ax.scatter(inh_r_nodes_x, inh_r_nodes_y, c=inh_r_colors,  
                                   s=inh_r_sizes, alpha=0.3, edgecolors='white', linewidth=0.37, label='Rerafractory Inhibitory (R)')
                    if len(inh_s_nodes_x) > 0:
                        ax.scatter(inh_s_nodes_x, inh_s_nodes_y, c=inh_s_colors,  
                                   s=inh_s_sizes, alpha=0.1, edgecolors='white', linewidth=0.1, label='Inactive Inhibitory (S)')
                    
                    ax.set_facecolor('white')  # Set axes background to white
                    ax.legend(loc='upper right', framealpha=0.8)
                    
                    # Plot edges with enhanced visualization
                    edges_list = list(g.edges())

                    # Subsample edges for faster plotting - only plot every Nth edge
                    max_edges_to_plot = 5000000
                    if len(edges_list) == 0:
                        subsample_rate = 1
                    else:
                        subsample_rate = max(1, len(edges_list) // max_edges_to_plot)

                    plotted_ee = plotted_ei = plotted_ie = plotted_ii = 0
                    plotted_input_e = plotted_input_i = 0

                    # Draw edges with varying properties based on node states
                    for i, (src, dst) in enumerate(edges_list):
                        if i % subsample_rate != 0:
                            continue
                        x_coords = [pos[src][0], pos[dst][0]]
                        y_coords = [pos[src][1], pos[dst][1]]
                        if src in excitation_nodes and dst in excitation_nodes:
                            ax.plot(x_coords, y_coords, exc_i_colors[0], alpha=0.92, linewidth=1.5, linestyle='-')
                            
                            plotted_ee += 1
                        elif src in inhibitory_nodes and dst in inhibitory_nodes:
                            ax.plot(x_coords, y_coords, inh_i_colors[0], alpha=0.92, linewidth=1.5, linestyle='--')
                            
                            plotted_ii += 1
                        elif src in excitation_nodes and dst in inhibitory_nodes:
                            ax.plot(x_coords, y_coords, exc_i_colors[-1], alpha=0.8, linewidth=1.2, linestyle=':')
                            # draw_gradient_edge(
                            #                     ax,
                            #                     (pos[src][0], pos[src][1]),
                            #                     (pos[dst][0], pos[dst][1]),
                            #                     c0=exc_i_colors[0],      # source (excitatory)
                            #                     c1=inh_i_colors[0],    # destination (inhibitory)
                            #                     alpha=0.8,
                            #                     linewidth=1.2,
                            #                     linestyle=':',
                            #                 )
                            plotted_ei += 1
                        elif src in inhibitory_nodes and dst in excitation_nodes:
                            ax.plot(x_coords, y_coords, inh_i_colors[-1], alpha=0.8, linewidth=1.2, linestyle='-.')
                            # draw_gradient_edge(
                            #                     ax,
                            #                     (pos[src][0], pos[src][1]),
                            #                     (pos[dst][0], pos[dst][1]),
                            #                     c0=inh_i_colors[0],    # source (inhibitory)
                            #                     c1=exc_i_colors[0],      # destination (excitatory)
                            #                     alpha=0.8,
                            #                     linewidth=1.2,
                            #                     linestyle='-.',
                            #                 )
                            plotted_ie += 1
                        # Draw input edges
                        elif src in excitatory_inputs:
                            # ax.plot(x_coords, y_coords, 'gold', alpha=0.7, linewidth=1.0, linestyle='-.', label='input_e')
                            ax.annotate(
                                        '',
                                        xy=(pos[dst][0], pos[dst][1]),        # arrowhead at destination
                                        xytext=(pos[src][0], pos[src][1]),    # start at source
                                        arrowprops=dict(
                                            arrowstyle='->',
                                            color='gold',
                                            alpha=0.7,
                                            linewidth=1.0,
                                            shrinkA=6,  # avoid overlapping source node
                                            shrinkB=6,  # avoid overlapping destination node
                                            zorder=5,
                                        )
                                    )
                            plotted_input_e += 1
                        elif src in inhibitory_inputs:
                            # ax.plot(x_coords, y_coords, 'grey', alpha=0.7, linewidth=1.0, linestyle='--', label='input_i')
                            ax.annotate(
                                        '',
                                        xy=(pos[dst][0], pos[dst][1]),
                                        xytext=(pos[src][0], pos[src][1]),
                                        arrowprops=dict(
                                            arrowstyle='->',
                                            color='grey',
                                            alpha=0.7,
                                            linewidth=1.0,
                                            shrinkA=6,
                                            shrinkB=6,
                                            zorder=5,
                                        )
                                    )
                            plotted_input_i += 1
                                                    

                    ax.set_title(f'{network_name} Dynamic S->I->R->S epidemic model: Frame {count}\n'
                                 f'exc_S={exc_inactive_count} | exc_I={exc_active_count} | exc_R={exc_refractory_count}\n'
                                 f'inh_S={inh_inactive_count} | inh_I={inh_active_count} | inh_R={inh_refractory_count}\n'
                                 f'ee={plotted_ee} | ii={plotted_ii} | ei={plotted_ei} | ie={plotted_ie}\n'
                                 f'exc inputs: {plotted_input_e} | inh inputs: {plotted_input_i}')
                    ax.set_aspect('equal')
                    
                    # Set fixed axis limits to show gradual spreading effect
                    # Calculate global limits based on all positions across all frames
                    if len(all_x_positions) > 0 and len(all_y_positions) > 0:
                        x_min, x_max = min(all_x_positions), max(all_x_positions)
                        y_min, y_max = min(all_y_positions), max(all_y_positions)
                        x_range = x_max - x_min
                        y_range = y_max - y_min
                        
                        # Add fixed padding around the network
                        padding = 0.1
                        padding_x = x_range * padding
                        padding_y = y_range * padding
                        
                        # Apply fixed axis limits with padding
                        ax.set_xlim(x_min - padding_x, x_max + padding_x)
                        ax.set_ylim(y_min - padding_y, y_max + padding_y)
                    ax.grid(True, alpha=0.2)
                        
                    # Save frame as PNG file with even dimensions
                    plt.savefig(f'{network_frames_dir}/frame_{count:04d}.png', dpi=200, bbox_inches='tight', facecolor='white')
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
            print(f"ffmpeg -framerate 10 -pattern_type glob -i '{network_frames_dir}/frame_*.png' -vf 'scale=trunc(iw/2)*2:trunc(ih/2)*2' -c:v libx264 -pix_fmt yuv420p {network_name}_combined_adv.mp4")
            print("\nAlternatively, you can create an animated GIF using ImageMagick:")
            print(f"convert -delay 10 {network_frames_dir}/*.png {network_name}_combined_adv.gif")
            print("\nOr create an animated GIF with optimization:")
            print(f"convert -delay 10 -loop 0 {network_frames_dir}/*.png -scale 800x800 -coalesce -fuzz 5% -layers Optimize {network_name}_combined_adv.gif")
            print("\nThis will create an animated GIF from the saved frames.")
            print("\nTo run without saving frames, use: python gt_combined_ani_adv.py no_offscreen")
        else:
            print(f"\nRunning {network_name} without saving frames.")
            print("To save frames, run without arguments: python gt_combined_ani_adv.py")
        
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
        logging.error("No network parameter files found under %s", params_root)
        return
    selected = set(args.networks)
    for params_file in params_files:
        network_name = params_file.name.removesuffix("_gt_params.json")
        if not selected or network_name in selected:
            run_network(network_name, str(params_file.parent))


if __name__ == "__main__":
    main()