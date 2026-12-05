#!/usr/bin/env python3

"""
Network animation using graph-tool and matplotlib.
This script creates an animated visualization of neural networks.
"""
import os
from platform import node
import argparse
from pathlib import Path
os.environ["OMP_WAIT_POLICY"] = "active"
os.environ["OMP_NUM_THREADS"] = "16"
import json
import gi
gi.require_version('Gtk', '3.0')
# from gi.repository import Gtk, Gdk,GLib
from random import randint, shuffle
import numpy as np
from graph_tool.all import *

import matplotlib
matplotlib.use('Agg')
from matplotlib import colormaps, lines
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
K = 0.5            # preferred edge length

def load_network_data(network_name, data_dir):
    """
    Load network data from CSV files.
    Args:
        network_name (str): Name of the network to load
        data_dir (str): Directory containing the network data files
    Returns:
        tuple: (nodes_data, edges_data, num_nodes)
    """
    import csv
    data_dir = Path(data_dir)
    loaded = {}
    for suffix in ("nodes", "edges", "input_nodes", "input_edges"):
        csv_file = data_dir / f"{network_name}_{suffix}.csv"
        with csv_file.open("r", newline="", encoding="utf-8") as f:
            loaded[suffix] = list(csv.DictReader(f))

    params_file = data_dir / f"{network_name}_gt_params.json"
    with params_file.open("r", encoding="utf-8") as f:
        params_data = json.load(f)
    num_nodes = int(params_data.get("number_of_populations", len(loaded["nodes"])))
    num_input_nodes = int(params_data.get("number_input_vertices", len(loaded["input_nodes"])))
    return (
        loaded["nodes"], loaded["edges"], num_nodes,
        loaded["input_nodes"], loaded["input_edges"], num_input_nodes,
    )


def accelerated_network_metrics(g):
    """
    Compute network metrics using GPU acceleration when available.
    """
    metrics = {}
    try:
        degrees = [v.out_degree() for v in g.vertices()]
        metrics['avg_degree'] = np.mean(degrees)
        metrics['max_degree'] = max(degrees)
        metrics['min_degree'] = min(degrees)
            
    except Exception as e:
        logger.warning(f"Error computing accelerated metrics: {e}")
        # Fallback to basic metrics
        metrics['node_count'] = g.num_vertices()
        metrics['edge_count'] = g.num_edges()
    
    return metrics

def print_accelerated_network_info(g):
    """
    Print network information using GPU-accelerated metrics when available.
    """
    metrics = accelerated_network_metrics(g)
    print(f"Network Info:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")

# Modify the network runner to use the new accelerated metrics
def run_network(network_name, data_dir):
    print(f"Loading network: {network_name}")
    try:
        nodes_data, edges_data, num_nodes, input_nodes_data, input_edges_data, num_input_nodes = load_network_data(network_name, data_dir)
        g = price_network(num_nodes + num_input_nodes, c=0.3, directed=False)
        
        node_id_to_index = {}
        for i, node_info in enumerate(nodes_data):
            node_id_to_index[node_info['node_id']] = i
        input_id_to_index = {}
        for i, node_info in enumerate(input_nodes_data):
            input_id_to_index[node_info['component']] = i

        edge_to_idx = {}
        for i, edge_info in enumerate(edges_data):
            edge_to_idx[edge_info['source'], edge_info['target']] = i
        edge_count = 0
        for edge_info in edges_data:
            src_id = edge_info['source']
            tgt_id = edge_info['target']
            if src_id in node_id_to_index and tgt_id in node_id_to_index:
                src_idx = node_id_to_index[src_id]
                tgt_idx = node_id_to_index[tgt_id]
                g.add_edge(src_idx, tgt_idx)
                # if src_idx != tgt_idx:
            edge_count += 1

        input_edge_to_idx = {}
        for i, input_edge_info in enumerate(input_edges_data):
            input_edge_to_idx[input_edge_info['source'], input_edge_info['target']] = i
        input_edge_count = 0
        for input_edge_info in input_edges_data:
            input_src_id = input_edge_info['source']
            input_tgt_id = input_edge_info['target']
            if input_src_id in input_id_to_index and input_tgt_id in node_id_to_index:
                input_src_idx = input_id_to_index[input_src_id]
                input_tgt_idx = node_id_to_index[input_tgt_id]
                g.add_edge(input_src_idx, input_tgt_idx)
            input_edge_count += 1
        print(f"Node type distribution:edges:{edge_count},input_edges:{input_edge_count}")
        # Generate layout using GPU-accelerated graph-tool if available
        pos = sfdp_layout(g, K=K, cooling_step=0.99, C=0.5, multilevel=True, R=8, gamma=1)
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
        edge_index_map = {e: i for i, e in enumerate(g.edges())}
        # This function will be called repeatedly to update the vertex layout
        def update_state():
            nonlocal count, all_x_positions, all_y_positions, edge_index_map

            # Perform fewer iterations of the layout step for faster processing
            sfdp_layout(g, pos=pos, K=K, init_step=step, max_iter=1)  

            # Perform edge rewiring with reduced frequency for better performance
            if len(edges) > 0 and count % 3 == 0:  # Only rewire every 3rd frame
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
                            new_edge = g.add_edge(s1, t2)
                            edges[edge_index] = new_edge
            if count > 0 and count % 1000 == 0:  # More frequent logging
                print(f"Processed {count} frames")
                if count % 1000 == 0:  # Reduced frequency of metric calculation
                    print_accelerated_network_info(g)
                    if len(edges) > 0 and count % 2 == 0:
                        for i in range(500):  # Limit rewiring iterations for performance
                            i = randint(0, len(edges))
                            e = list(edges[i])
                            shuffle(e)
                            s1, t1 = e
                            t2 = g.vertex(randint(0, g.num_vertices()))
                            if (norm(pos[s1].a - pos[t2].a) <= norm(pos[s1].a - pos[t1].a) and
                                s1 != t2 and                      # no self-loops
                                t1.out_degree() > 0 and           # less strict on isolated vertices
                                t2 not in s1.out_neighbors()):    # no parallel edges

                                g.remove_edge(edges[i])
                                edges[i] = g.add_edge(s1, t2)            
            count += 1

            # if doing an offscreen animation, save frame as PNG
            if offscreen:
                # Save every 5nd frame to increase frame rate
                if count % 10 == 0:  # Changed from every 10th to every 5nd frame
                    # Create frame as PNG file
                    try:
                        # Create a matplotlib figure for this frame with consistent dimensions
                        fig, ax = plt.subplots(1, 1, figsize=(8, 8), dpi=200)
                        
                        # Extract positions for plotting
                        x_pos = [pos[v][0] for v in g.vertices()]
                        y_pos = [pos[v][1] for v in g.vertices()]
                        nodes_x, nodes_y = [], []
                        # sizes = np.random.uniform(1, 15, len(x_pos))
                        sizes = []
                        colors = np.random.uniform(0.4, 0.9, len(x_pos))
                        for v in g.vertices():
                            nodes_x.append(pos[v][0])
                            nodes_y.append(pos[v][1])
                            sizes.append(20)
                        ax.scatter(nodes_x, nodes_y, c=colors, s=sizes, cmap='viridis', zorder=1,linewidths=1, edgecolors='white', alpha=0.8)
                                   
                        # Identify internal edges (both source and target are regular network nodes)
                        renewal_edges = []
                        for e in g.edges():
                            src_idx = int(e.source())
                            tgt_idx = int(e.target())
                            if src_idx < num_nodes and tgt_idx < num_nodes:
                                renewal_edges.append(e)
                        
                        # Identify input edges (source is an input node, target is a regular network node)
                        renewal_input_edges = []
                        for e in g.edges():
                            src_idx = int(e.source())
                            tgt_idx = int(e.target())
                            # Check if source is an input node and target is a regular network node
                            if src_idx >= num_nodes and tgt_idx < num_nodes:
                                renewal_input_edges.append(e)
                        
                        if len(renewal_edges) > 0:
                            subsample_rate = max(1, len(renewal_edges) // 100000000)  # the more edges the delicate
                            plotted_edges = 0
                            for edge_idx, current_edge in enumerate(renewal_edges):
                                current_edge = renewal_edges[edge_idx]
                                if edge_idx % subsample_rate == 0 and plotted_edges < 100000000 :  # Cap at 100000 edges
                                    s1, t1 = current_edge
                                    x_coords = [pos[s1][0], pos[t1][0]]
                                    y_coords = [pos[s1][1], pos[t1][1]]
                                    edge_color = 'red'
                                    ax.plot(x_coords, y_coords, edge_color, alpha=0.7, linewidth=0.5, zorder=2, linestyle='-')
                                    plotted_edges += 1
                        if len(renewal_input_edges) > 0:
                            subsample_rate = max(1, len(renewal_input_edges) // 100000000)  # the more edges the delicate
                            plotted_input_edges = 0
                            for edge_idx, current_edge in enumerate(renewal_input_edges):
                                current_edge = renewal_input_edges[edge_idx]
                                if edge_idx % subsample_rate == 0 and plotted_input_edges < 100000000 :  # Cap at 100000 edges
                                    s1, t1 = current_edge
                                    x_coords = [pos[s1][0], pos[t1][0]]
                                    y_coords = [pos[s1][1], pos[t1][1]]
                                    edge_color = 'gold'
                                    ax.plot(x_coords, y_coords, edge_color, alpha=0.7, linewidth=0.5, zorder=2, linestyle='-')
                                    plotted_input_edges += 1
                        ax.set_title(f'{network_name} Dynamic layout Frame {count}\n Edges: {len(renewal_edges)} | Input edges: {len(renewal_input_edges)}', fontsize=10)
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
                
                if count >= max_count:
                    print("Animation complete")
                    return False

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
            print(f"ffmpeg -framerate 10 -pattern_type glob -i '{network_frames_dir}/frame_*.png' -vf 'scale=trunc(iw/2)*2:trunc(ih/2)*2' -c:v libx264 -pix_fmt yuv420p {network_name}_dynamic.mp4")
            print("\nAlternatively, you can create an animated GIF using ImageMagick:")
            print(f"convert -delay 10 {network_frames_dir}/*.png {network_name}_dynamic.gif")
            print("\nOr create an animated GIF with optimization:")
            print(f"convert -delay 10 -loop 0 {network_frames_dir}/*.png -scale 800x800 -coalesce -fuzz 5% -layers Optimize {network_name}_dynamic.gif")
            print("\nThis will create an animated GIF from the saved frames.")
        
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
    parser.add_argument("networks", nargs="*", help="Optional network names; omit to run all discovered networks.")
    args = parser.parse_args()

    params_root = args.params_root.expanduser().resolve()
    params_files = sorted(params_root.rglob("*_gt_params.json"))
    if not params_files:
        logger.error("No network parameter files found under %s", params_root)
        return

    selected = set(args.networks)
    for params_file in params_files:
        network_name = params_file.name.removesuffix("_gt_params.json")
        if not selected or network_name in selected:
            run_network(network_name, str(params_file.parent))


if __name__ == "__main__":
    main()