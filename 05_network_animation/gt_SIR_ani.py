#!/usr/bin/env python3

"""
Network animation using graph-tool and matplotlib.
This script creates an animated visualization of neural networks.
"""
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
step = 0.005       # move step
K = 0.5            # preferred edge length

# SIRS Model parameters
x = 0.001   # spontaneous outbreak probability
r = 0.1     # I->R probability
s = 0.01    # R->S probability

from network_utils import (
    state_to_rgba, draw_gradient_edge,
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
        # inhibitory_nodes = network.inhibitory_nodes
        # excitation_nodes = network.excitation_nodes
        # inhibitory_inputs = network.inhibitory_inputs
        # excitatory_inputs = network.excitatory_inputs

        # Generate layout using graph-tool
        pos = sfdp_layout(g, cooling_step=0.99, C=100, multilevel=True, R=20, gamma=1)
        # Adjusted parameters for smoother animation
        x = 0.001   # spontaneous outbreak probability
        r = 0.1    # I->R probability
        s = 0.01   # R->S probability

        ini_state = g.new_vp("vector<double>")
        for v in g.vertices():
            ini_state[v] = S

        curr_state = g.new_vp("vector<double>")
        prev_state = g.new_vp("vector<double>")
        for v in g.vertices():
            curr_state[v] = S  # Start all nodes in inactive state
            prev_state[v] = ini_state[v] = S
        
        newly_transmited = g.new_vp("bool")
        refractory = g.new_vp("bool")

        edges = list(g.edges())    
        max_count = 300
        offscreen = True
        network_frames_dir = f"./frames/{network_name}"
        if offscreen and not os.path.exists(network_frames_dir):
            os.makedirs(network_frames_dir)
            print(f"Created network frames directory: {network_frames_dir}")
        
        count = 0
        frame_limits = None  # To store axis limits for consistent frame sizes
        vertex_index_map = {v: i for i, v in enumerate(g.vertices())}

        # This function will be called repeatedly to update the vertex layout
        def update_state():
            nonlocal count, frame_limits, vertex_index_map
            newly_transmited.a = False
            refractory.a = False
            
            # Count states for debugging
            active_count = 0
            inactive_count = 0
            refractory_count = 0
            # Count current states before updating
            for v in g.vertices():
                if curr_state[v] == I:  # active
                    active_count += 1
                elif curr_state[v] == S:  # inactive
                    inactive_count += 1
                elif curr_state[v] == R:  # refractory
                    refractory_count += 1
            print(f"Frame {count}: Active={active_count} | Inactive={inactive_count} | Refractory={refractory_count}")
            
            # Randomly make a few nodes initially infected to start the simulation
            if count == 0 and active_count == 0:
                vs = list(g.vertices())
                shuffle(vs)
                nodes = [v for v in vs if vertex_index_map[v] in node_id_to_index]
                input_nodes = [v for v in vs if vertex_index_map[v] in input_id_to_index]
                num_initial_infections = min(25, len(nodes), len(input_nodes))  # Infect at most 25 nodes
                for i in range(num_initial_infections):
                    if i < len(nodes):
                        curr_state[nodes[i]] = I
                        newly_transmited[nodes[i]] = True
                    if i < len(input_nodes):
                        curr_state[input_nodes[i]] = I
                        newly_transmited[input_nodes[i]] = True

            vs = list(g.vertices())
            shuffle(vs)
            for v in vs:
                v_idx = vertex_index_map[v]
                is_pop = (v_idx in nodes_data)
                is_input = (v_idx in input_nodes_data)
                if curr_state[v] == I:  # active
                    if random() < r:
                        curr_state[v] = R
                elif curr_state[v] == S:  # inactive
                    if random() < x:
                        curr_state[v] = I
                        newly_transmited[v] = True
                    else:
                        ns = list(v.out_neighbors())
                        if len(ns) > 0:
                            w = ns[randint(0, len(ns))]  # choose a random neighbor
                            if curr_state[w] == I:
                                curr_state[v] = I
                                newly_transmited[v] = True
                elif random() < s:
                    curr_state[v] = S
                if curr_state[v] == R:
                    refractory[v] = True


            # Save frame as PNG
            if offscreen:
                # Save every 5th frame for better performance
                if count % 5 != 0 and count != max_count - 1:
                    count += 1
                    for v in g.vertices():
                        prev_state[v] = curr_state[v]
                    return True
                
                # Save frame as PNG file
                try:
                    # Create a matplotlib figure for this frame with even dimensions
                    # Using 10x10 inches at 80 DPI gives 800x800 pixels (even dimensions)
                    fig, ax = plt.subplots(1, 1, figsize=(12, 12), dpi=250)
                    fig.patch.set_facecolor('white')  # Set figure background to white
                    
                    # Extract positions for plotting
                    x_pos = [pos[v][0] for v in g.vertices()]
                    y_pos = [pos[v][1] for v in g.vertices()]
                    
                    colors = []
                    sizes = []
                    for v in g.vertices():
                        deg = v.out_degree() + v.in_degree()

                        colors.append(state_to_rgba(S))
                        sizes.append(15 + deg * 1.5)
                    ax.scatter(x_pos, y_pos, c=colors, s=sizes, alpha=0.7, edgecolors='white', linewidth=0.5)

                    # Draw halos around active vertices for better visibility
                    active_x_pos, active_y_pos = [], []
                    active_colors, acitve_sizes = [], []
                    for v in g.vertices():
                        deg = v.out_degree() + v.in_degree()

                        if curr_state[v] == I:  # If vertex is active (infected)
                            active_x_pos.append(pos[v][0])
                            active_y_pos.append(pos[v][1])
                            active_colors.append(state_to_rgba(I))
                            acitve_sizes.append(30 + deg * 2.5)
                    if active_x_pos:
                        ax.scatter(active_x_pos, active_y_pos, c=active_colors, label='Active (I)', 
                                   s=acitve_sizes, alpha=0.5, edgecolors='white', linewidth=0.5)

                    inactive_x_pos, inactive_y_pos = [], []
                    inactive_colors, inactive_sizes = [], []
                    for v in g.vertices():
                        deg = v.out_degree() + v.in_degree()

                        if curr_state[v] == S:  # If vertex is inactive
                            inactive_x_pos.append(pos[v][0])
                            inactive_y_pos.append(pos[v][1])
                            inactive_colors.append(state_to_rgba(S))
                            inactive_sizes.append(10 + deg * 0.5)
                    if inactive_x_pos:
                        ax.scatter(inactive_x_pos, inactive_y_pos, c=inactive_colors, label='Inactive (S)', 
                                   s=inactive_sizes, alpha=0.5, edgecolors='white', linewidth=0.5)

                    refractory_x_pos, refractory_y_pos = [], []
                    refrac_colors, refrac_sizes = [], []
                    for v in g.vertices():
                        deg = v.out_degree() + v.in_degree()

                        if curr_state[v] == R:
                            refractory_x_pos.append(pos[v][0])
                            refractory_y_pos.append(pos[v][1])
                            refrac_colors.append(state_to_rgba(R))
                            refrac_sizes.append(15 + deg * 1.5)
                    if refractory_x_pos:
                        ax.scatter(refractory_x_pos, refractory_y_pos, c=refrac_colors, label='Refractory (R)', 
                                   s=refrac_sizes, alpha=0.7, edgecolors='white', linewidth=0.5)
                    ax.set_facecolor('white')  # Set axes background to white
                    
                    # Plot edges
                    edges_list = list(g.edges())
                    # Subsample edges for faster plotting - only plot every Nth edge
                    subsample_rate = max(1, len(edges_list) // 50000000)  # the more edges the delicate
                    plotted_edges = 0
                    for i, e in enumerate(edges_list):
                        if i % subsample_rate == 0 and plotted_edges < 50000000:  # Cap at 50000000 edges
                            src, dst = e
                            x_coords = [pos[src][0], pos[dst][0]]
                            y_coords = [pos[src][1], pos[dst][1]]
                            scr_state = curr_state[src]
                            dst_state = curr_state[dst]
                            if scr_state == I or dst_state == I:
                                # ax.plot(x_coords, y_coords, 'red', alpha=0.8, linewidth=0.8, linestyle='--')
                                draw_gradient_edge(
                                                    ax,
                                                    (pos[src][0], pos[src][1]),
                                                    (pos[dst][0], pos[dst][1]),
                                                    c0=active_colors[0],    # source (inhibitory)
                                                    c1=active_colors[-1],      # destination (excitatory)
                                                    alpha=0.8,
                                                    linewidth=1.2,
                                                    linestyle='-.',
                                                )
                            elif scr_state == R or dst_state == R:
                                # ax.plot(x_coords, y_coords, 'blue', alpha=0.4, linewidth=0.4, linestyle='-')
                                draw_gradient_edge(
                                                    ax,
                                                    (pos[src][0], pos[src][1]),
                                                    (pos[dst][0], pos[dst][1]),
                                                    c0=refrac_colors[0],    # source (inhibitory)
                                                    c1=refrac_colors[-1],      # destination (excitatory)
                                                    alpha=0.8,
                                                    linewidth=1.2,
                                                    linestyle='-.',
                                                )
                            elif scr_state == S or dst_state == S:
                                # ax.plot(x_coords, y_coords, 'gold', alpha=0.7, linewidth=0.7, linestyle=':')
                                draw_gradient_edge(
                                                    ax,
                                                    (pos[src][0], pos[src][1]),
                                                    (pos[dst][0], pos[dst][1]),
                                                    c0=inactive_colors[0],    # source (inhibitory)
                                                    c1=inactive_colors[-1],      # destination (excitatory)
                                                    alpha=0.8,
                                                    linewidth=1.2,
                                                    linestyle='-.',
                                                )
                        plotted_edges += 1
                    ax.set_title(f'{network_name} S->I->R->S epidemic model: Frame {count}\n'
                                 f' Active={active_count} | Inactive={inactive_count} | Refractory={refractory_count}')
                    ax.set_aspect('equal')
                    
                    # Set fixed axis limits to ensure consistent frame sizes
                    if count == 0:  # Calculate limits only once for consistency
                        x_min, x_max = min(x_pos), max(x_pos)
                        y_min, y_max = min(y_pos), max(y_pos)
                        x_range = x_max - x_min
                        y_range = y_max - y_min
                        # Add some padding (10%)
                        padding_x = x_range * 0.1
                        padding_y = y_range * 0.1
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
                prev_state[v] = curr_state[v]
            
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
            print(f"ffmpeg -framerate 10 -pattern_type glob -i '{network_frames_dir}/frame_*.png' -vf 'scale=trunc(iw/2)*2:trunc(ih/2)*2' -c:v libx264 -pix_fmt yuv420p {network_name}_state.mp4")
            print("\nAlternatively, you can create an animated GIF using ImageMagick:")
            print(f"convert -delay 5 {network_frames_dir}/*.png {network_name}_state.gif")
            print("\nOr create an animated GIF with optimization:")
            print(f"convert -delay 5 -loop 0 {network_frames_dir}/*.png -scale 800x800 -coalesce -fuzz 5% -layers Optimize {network_name}_state.gif")
            print("\nThis will create an animated GIF from the saved frames.")
            print("\nTo run without saving frames, use: python gt_state_ani.py no_offscreen")
        else:
            print("\nRunning without saving frames.")
            print("To save frames, run without arguments: python gt_state_ani.py")
        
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