#!/usr/bin/env python3

"""
Network animation using graph-tool and matplotlib.
This script creates an animated visualization of neural networks.
"""
import os
os.environ["OMP_WAIT_POLICY"] = "active"
os.environ["OMP_NUM_THREADS"] = "16"
import argparse
import json
from pathlib import Path
import gi
gi.require_version('Gtk', '3.0')
# from gi.repository import Gtk, Gdk,GLib
from random import randint, shuffle, random
import numpy as np
from graph_tool.all import *
from matplotlib import colormaps, lines

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
plt.switch_backend("cairo")
from numpy.linalg import norm
from numpy.random import *
import scipy.stats
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants for layout
step = 0.005       # move step
K = 0.1            # preferred edge length

def accelerated_array_operation(arr, operation='norm'):
    if operation == 'norm':
        return np.linalg.norm(arr)
    elif operation == 'mean':
        return np.mean(arr)
    return arr

from network_utils import draw_gradient_edge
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

        # Generate layout using GPU-accelerated graph-tool if available
        pos = sfdp_layout(g, K=K, cooling_step=0.99, C=0.3, multilevel=True, R=8, gamma=1)
        
        # list of edges
        edges = list(g.edges())
        
        
        max_count = 300  
        offscreen = True  # Enable offscreen rendering to save frames
        
        # Ensure frames directory exists
        network_frames_dir = f"./frames/{network_name}"
        if offscreen and not os.path.exists(network_frames_dir):
            os.makedirs(network_frames_dir)
            print(f"Created network frames directory: {network_frames_dir}")

        # Counter for animation frames
        count = 0
        all_x_positions = []
        all_y_positions = []
        vertex_index_map = {v: i for i, v in enumerate(g.vertices())}
        
        # This function will be called repeatedly to update the vertex layout
        def update_state():
            nonlocal count, all_x_positions, all_y_positions, vertex_index_map
            count += 1
            # Perform fewer iterations of the layout step for faster processing
            sfdp_layout(g, pos=pos, K=K, init_step=step, max_iter=1)  
            
            # Perform edge rewiring with reduced frequency for better performance
            if len(edges) > 0 and count % 2 == 0:  # Only rewire every 3rd frame
                edge_indices = [randint(0, len(edges)-1) for _ in range(min(1000, len(edges)))]  # Reduced from 20
                        
                # Process selected edges
                for edge_index in edge_indices:
                    if edge_index < len(edges):  # Bounds check
                        e = list(edges[edge_index])
                        shuffle(e)
                        s1, t1 = e
                        t2 = g.vertex(randint(0, g.num_vertices()))
                        # Looser conditions for rewiring to increase frequency
                        if (norm(pos[s1].a - pos[t2].a) <= norm(pos[s1].a - pos[t1].a) and
                            s1 != t2 and                      # no self-loops
                            t1.out_degree() > 0 and           # less strict on isolated vertices
                            t2 not in s1.out_neighbors()):    # no parallel edges

                            g.remove_edge(edges[edge_index])
                            new_e = g.add_edge(s1, t2)
                            edges[edge_index] = new_e

                            

            # if doing an offscreen animation, save frame as PNG
            if offscreen:
                # Save every 5nd frame to increase frame rate
                if count % 10 == 0:  # Changed from every 10th to every 5nd frame
                    # Create frame as PNG file
                    try:
                        # Create a matplotlib figure for this frame with consistent dimensions
                        fig, ax = plt.subplots(1, 1, figsize=(12, 12), dpi=200)
                        
                        # Extract positions for plotting
                        x_pos = [pos[v][0] for v in g.vertices()]
                        y_pos = [pos[v][1] for v in g.vertices()]
                        
                        exc_nodes_x, exc_nodes_y, exc_sizes = [], [], []
                        inh_nodes_x, inh_nodes_y, inh_sizes = [], [], []

                        for v in g.vertices():
                            v_idx = vertex_index_map[v]
                            deg = v.out_degree() + v.in_degree() #
                            is_excitatory = (v_idx in excitation_nodes) or (v_idx in excitatory_inputs)
                            is_inhibitory = (v_idx in inhibitory_nodes) or (v_idx in inhibitory_inputs)
                            if is_excitatory:
                                exc_nodes_x.append(pos[v][0])
                                exc_nodes_y.append(pos[v][1])
                                exc_sizes.append(35 + deg * 2.5)
                                
                            elif is_inhibitory:
                                inh_nodes_x.append(pos[v][0])
                                inh_nodes_y.append(pos[v][1])
                                inh_sizes.append(20 + deg * 1.5)

                        # Plot nodes by state with distinct visual properties
                        if len(exc_nodes_x) > 0:
                            ax.scatter(exc_nodes_x, exc_nodes_y, c='red', label='Excitatory', 
                                        s=exc_sizes, alpha=0.45, edgecolors='white', linewidth=.6, )
                        
                        if len(inh_nodes_x) > 0:
                            ax.scatter(inh_nodes_x, inh_nodes_y, c='green', label='Inhibitory', 
                                        s=inh_sizes, alpha=0.45, edgecolors='white', linewidth=.6, )
                        
                        ax.set_facecolor('white')  # Set axes background to white
                        ax.legend(loc='upper right', framealpha=0.8)

                        # Get all edges in the graph
                        edges_list = list(g.edges())
                        
                        # subsample_rate = max(1, len(edges_list) // 5000000)  # Increase the number of edges shown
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

                            # Draw recurrent edges
                            if src in excitation_nodes and dst in excitation_nodes:
                                ax.plot(x_coords, y_coords, 'red', alpha=0.92, linewidth=1.5, linestyle='-')
                                
                                plotted_ee += 1
                            elif src in inhibitory_nodes and dst in inhibitory_nodes:
                                ax.plot(x_coords, y_coords, 'green', alpha=0.92, linewidth=1.5, linestyle='--')
                                
                                plotted_ii += 1
                            elif src in excitation_nodes and dst in inhibitory_nodes:
                                # ax.plot(x_coords, y_coords, 'pink', alpha=0.8, linewidth=1.2, linestyle=':')
                                draw_gradient_edge(
                                                    ax,
                                                    (pos[src][0], pos[src][1]),
                                                    (pos[dst][0], pos[dst][1]),
                                                    c0='red',      # source (excitatory)
                                                    c1='green',    # destination (inhibitory)
                                                    alpha=0.8,
                                                    linewidth=1.2,
                                                    linestyle=':',
                                                )
                                plotted_ei += 1
                            elif src in inhibitory_nodes and dst in excitation_nodes:
                                # ax.plot(x_coords, y_coords, 'blue', alpha=0.8, linewidth=1.2, linestyle='-.')
                                draw_gradient_edge(
                                                    ax,
                                                    (pos[src][0], pos[src][1]),
                                                    (pos[dst][0], pos[dst][1]),
                                                    c0='green',    # source (inhibitory)
                                                    c1='red',      # destination (excitatory)
                                                    alpha=0.8,
                                                    linewidth=1.2,
                                                    linestyle='-.',
                                                )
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
                            
                        ax.set_title(
                            f'{network_name} Dynamic layout: Frame {count}\n'
                            f'ee={plotted_ee} | ii={plotted_ii} | ei={plotted_ei} | ie={plotted_ie}\n'
                            f'exc inputs: {plotted_input_e} | inh inputs: {plotted_input_i}'
                        )
                        ax.set_aspect('equal')
                        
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
                        # Save frame as PNG file with consistent size
                        plt.savefig(f'{network_frames_dir}/frame_{count:04d}.png', dpi=200, bbox_inches='tight', facecolor='white')
                        plt.close(fig)
                        print(f"Saved frame {count}")
                    except Exception as e:
                        print(f"Error saving frame {count}: {e}")
                        import traceback
                        traceback.print_exc()
                return count < max_count
            return True
        
        print("Starting animation loop...")
        while update_state():
            pass
        print("Animation finished")
        
        # Provide instructions for combining frames
        if offscreen:
            print(f"\nFrames saved to {network_frames_dir}/ directory")
            print("\nTo combine frames into a video, you can use ffmpeg:")
            print(f"ffmpeg -framerate 10 -pattern_type glob -i '{network_frames_dir}/frame_*.png' -vf 'scale=trunc(iw/2)*2:trunc(ih/2)*2' -c:v libx264 -pix_fmt yuv420p {network_name}_dynamic_adv.mp4")
            print("\nAlternatively, you can create an animated GIF using ImageMagick:")
            print(f"convert -delay 10 {network_frames_dir}/*.png {network_name}_dynamic_adv.gif")
            print("\nOr create an animated GIF with optimization:")
            print(f"convert -delay 10 -loop 0 {network_frames_dir}/*.png -scale 800x800 -coalesce -fuzz 5% -layers Optimize {network_name}_dynamic_adv.gif")
            print("\nThis will create an animated GIF from the saved frames.")
        
    except FileNotFoundError as e:
        print(f"Error: Could not find required files: {e}")
        print("Make sure the gt/params directory contains the required files.")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


def main():
    script_dir = Path(__file__).resolve().parent
    default_params_root = script_dir.parent / "gt" / "params"
    parser = argparse.ArgumentParser(
        description="Animate every graph-tool network found under gt/params."
    )
    parser.add_argument(
        "--params-root",
        type=Path,
        default=default_params_root,
        help="Directory containing network parameter subdirectories.",
    )
    parser.add_argument(
        "networks",
        nargs="*",
        help="Optional network names to run. If omitted, all discovered networks run.",
    )
    args = parser.parse_args()

    params_root = args.params_root.expanduser().resolve()
    params_files = sorted(params_root.rglob("*_gt_params.json"))
    if not params_files:
        logger.error("No network parameter files found under %s", params_root)
        return

    selected = set(args.networks)
    for params_file in params_files:
        network_name = params_file.name.removesuffix("_gt_params.json")
        if selected and network_name not in selected:
            continue
        run_network(network_name, str(params_file.parent))


if __name__ == "__main__":
    main()