#!/usr/bin/env python3

"""
3D Combined Network animation using graph-tool and matplotlib.
This script creates an animated visualization of neural networks showing both
dynamic network topology changes and node state transitions in 3D space.

General CLI: run for one or more models without editing the source.
Usage:
# Run a single model (defaults):
python animate_model.py --model C2T

# Run multiple models in sequence:
python animate_model.py --models C2T M1 M2

# Use a custom data directory:
python animate_model.py --model C2T --data-dir /path/to/params/C2T

# Faster renders (save fewer frames, lower DPI):
python animate_model.py --model C2T --frame-skip 10 --dpi 120 --max-frames 150

# Also generate MP4 + GIF after frames:
python animate_model.py --model C2T --make-video --make-gif --fps 15

# Run interactively (no offscreen):
python animate_model.py --model C2T --no-offscreen

# Tweak SIRS/layout:
python animate_model.py --model C2T --x 0.002 --r 0.08 --s 0.02 --K 0.4 --rewire-every 3

# batch over an entire folder of models:
python animate_model.py --models $(ls gt/params | sort)

"""

import argparse
import csv
import json
import os
import sys
from random import randint, random, seed, shuffle

import gi

gi.require_version("Gtk", "3.0")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.switch_backend("cairo")
import numpy as np
from graph_tool.all import *
from numpy.linalg import norm
from numpy.random import seed as seed_rng

# Environment settings
os.environ["OMP_WAIT_POLICY"] = "active"
os.environ["OMP_NUM_THREADS"] = "16"
os.environ["KERAS_BACKEND"] = "jax"
os.environ["TF_USE_LEGACY_KERAS"] = "1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 3D SIRS network animation from gt/params CSV/JSON exports.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model selection
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument(
        "--model",
        type=str,
        help="Single model name (e.g. C2T)",
    )
    model_group.add_argument(
        "--models",
        nargs="+",
        type=str,
        help="List of model names (e.g. C2T CT IT)",
    )

    # Paths
    parser.add_argument(
        "--params-root",
        type=str,
        default="gt/params",
        help="Root directory containing model folders",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Override: full path to model params folder (e.g. gt/params/C2T)",
    )
    parser.add_argument(
        "--frames-root",
        type=str,
        default="./frames",
        help="Root directory to save frames",
    )

    # Animation
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument(
        "--offscreen",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Render to PNG frames",
    )
    parser.add_argument("--frame-skip", type=int, default=5)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--figsize", type=float, nargs=2, default=(15, 15))

    # Layout
    parser.add_argument("--K", type=float, default=0.5)
    parser.add_argument("--step", type=float, default=0.005)

    # SIRS
    parser.add_argument("--x", type=float, default=0.001)
    parser.add_argument("--r", type=float, default=0.1)
    parser.add_argument("--s", type=float, default=0.01)

    # Edge drawing
    parser.add_argument("--edge-subsample-3d", type=int, default=1,
                        help="Plot every Nth edge in 3D (higher = faster)")
    parser.add_argument("--edge-subsample-2d", type=int, default=1,
                        help="Plot every Nth edge in 2D projection")
    parser.add_argument("--edge-cap", type=int, default=100000,
                        help="Max edges to plot per frame")

    # Seeding
    parser.add_argument("--seed", type=int, default=42)

    # Post-processing
    parser.add_argument("--make-video", action="store_true")
    parser.add_argument("--make-gif", action="store_true")
    parser.add_argument("--fps", type=int, default=10)

    return parser.parse_args()


def load_network_data(network_name: str, data_dir: str):
    """Load network data exactly as in the original script"""
    nodes_file = os.path.join(data_dir, f"{network_name}_nodes.csv")
    nodes_data = []
    with open(nodes_file, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            nodes_data.append(row)

    input_nodes_file = os.path.join(data_dir, f"{network_name}_input_nodes.csv")
    input_nodes_data = []
    if os.path.exists(input_nodes_file):
        with open(input_nodes_file, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                input_nodes_data.append(row)

    edges_file = os.path.join(data_dir, f"{network_name}_edges.csv")
    edges_data = []
    with open(edges_file, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            edges_data.append(row)

    input_edges_file = os.path.join(data_dir, f"{network_name}_input_edges.csv")
    input_edges_data = []
    if os.path.exists(input_edges_file):
        with open(input_edges_file, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                input_edges_data.append(row)

    params_file = os.path.join(data_dir, f"{network_name}_gt_params.json")
    with open(params_file, "r") as f:
        params_data = json.load(f)
        num_nodes = params_data["number_of_populations"]
        num_input_nodes = params_data.get("number_input_vertices", len(input_nodes_data))

    return (
        nodes_data,
        edges_data,
        num_nodes,
        input_nodes_data,
        input_edges_data,
        num_input_nodes,
    )


def animate_single(network_name: str, args: argparse.Namespace):
    if args.data_dir:
        data_dir = args.data_dir
    else:
        data_dir = os.path.join(args.params_root, network_name)

    frames_dir = os.path.join(args.frames_root, network_name)

    print(f"Loading network: {network_name}")
    print(f"Data dir: {data_dir}")
    print(f"Frames dir: {frames_dir}")

    seed(args.seed)
    seed_rng(args.seed)
    np.random.seed(args.seed)

    (
        nodes_data,
        edges_data,
        num_nodes,
        input_nodes_data,
        input_edges_data,
        num_input_nodes,
    ) = load_network_data(network_name, data_dir)

    g = price_network(num_nodes + num_input_nodes, directed=False)

    node_id_to_index = {}
    for i, node_info in enumerate(nodes_data):
        if i >= num_nodes:
            break
        node_id_to_index[node_info["node_id"]] = i
    
    excitatory_nodes =set()
    inhibitory_nodes = set()
    for node_info in nodes_data:
        if node_info["node_id"] in node_id_to_index:
            if node_info["type"] == "Inh":
                inhibitory_nodes.add(node_id_to_index[node_info["node_id"]])
            elif node_info["type"] == "Exc":
                excitatory_nodes.add(node_id_to_index[node_info["node_id"]])
            
    for edge_info in edges_data:
        source_id = edge_info["source"]
        target_id = edge_info["target"]
        if source_id in node_id_to_index and target_id in node_id_to_index:
            source_idx = node_id_to_index[source_id]
            target_idx = node_id_to_index[target_id]
            if source_idx != target_idx:
                g.add_edge(source_idx, target_idx)

    input_id_to_index = {}
    for i, node_info in enumerate(input_nodes_data):
        if i >= num_input_nodes:
            break
        input_id_to_index[node_info["component"]] = i

    inhibitory_inputs = set()
    excitatory_inputs = set()
    for node_info in input_nodes_data:
        if node_info["component"] in input_id_to_index:
            if node_info["type"] == "Inh":
                inhibitory_inputs.add(input_id_to_index[node_info["component"]])
            elif node_info["type"] == "Exc":
                excitatory_inputs.add(input_id_to_index[node_info["component"]])

    for input_edge_info in input_edges_data:
        source_id = input_edge_info["source"]
        target_id = input_edge_info["target"]
        if source_id in input_id_to_index and target_id in node_id_to_index:
            source_idx = input_id_to_index[source_id]
            target_idx = node_id_to_index[target_id]
            g.add_edge(source_idx, target_idx)

    print(f"Graph: {g.num_vertices()} vertices, {g.num_edges()} edges")

    pos = sfdp_layout(g, K=args.K, cooling_step=0.99, C=100, mu=0.2, multilevel=True, R=20, gamma=1)

    curr_exc_state = g.new_vertex_property("vector<double>")
    prev_exc_state = g.new_vertex_property("vector<double>")
    newly_exc_transmited = g.new_vertex_property("bool")
    exc_refractory = g.new_vertex_property("bool")
    curr_inh_state = g.new_vertex_property("vector<double>")
    prev_inh_state = g.new_vertex_property("vector<double>")
    newly_inh_transmited = g.new_vertex_property("bool")
    inh_refractory = g.new_vertex_property("bool")

    x_pos_2d = [pos[v][0] for v in g.vertices()]
    y_pos_2d = [pos[v][1] for v in g.vertices()]

    if max(x_pos_2d) != min(x_pos_2d):
        x_pos_norm = [(x - min(x_pos_2d)) / (max(x_pos_2d) - min(x_pos_2d)) for x in x_pos_2d]
    else:
        x_pos_norm = [0.5] * len(x_pos_2d)
    if max(y_pos_2d) != min(y_pos_2d):
        y_pos_norm = [(y - min(y_pos_2d)) / (max(y_pos_2d) - min(y_pos_2d)) for y in y_pos_2d]
    else:
        y_pos_norm = [0.5] * len(y_pos_2d)

    degrees = [g.vertex(v).out_degree() for v in g.vertices()]
    sorted_indices = np.argsort(degrees)
    num_vertices = len(degrees)
    final_layers = [0] * num_vertices
    layer_sizes = [num_vertices // 8] * 8
    remainder = num_vertices % 8
    for i in range(remainder):
        layer_sizes[i] += 1
    idx = 0
    for layer in range(8):
        for i in range(layer_sizes[layer]):
            if idx < num_vertices:
                final_layers[sorted_indices[idx]] = layer
                idx += 1
    final_z_pos = [layer / 7.0 for layer in final_layers]

    vertex_index_map = {v: i for i, v in enumerate(g.vertices())}

    cmap_S = plt.get_cmap("tab20c")
    cmap_I = plt.get_cmap("coolwarm")
    cmap_R = plt.get_cmap("viridis")
    exc_S = list(cmap_S(0.1))[:4]
    exc_I = list(cmap_I(0.8))[:4]
    exc_R = list(cmap_R(0.2))[:4]
    inh_S = list(cmap_S(0.9))[:4]
    inh_I = list(cmap_I(0.2))[:4]
    inh_R = list(cmap_R(0.8))[:4]

    for v in g.vertices():
        curr_exc_state[v] = prev_exc_state[v] = exc_S
        curr_inh_state[v] = prev_inh_state[v] = inh_S

    edges_list_all = list(g.edges())

    if args.offscreen:
        os.makedirs(args.frames_root, exist_ok=True)
        os.makedirs(frames_dir, exist_ok=True)

    count = 0
    frame_limits = None
    max_count = args.max_frames

    while count < max_count:
        newly_exc_transmited.a = False
        newly_inh_transmited.a = False
        exc_refractory.a = False
        inh_refractory.a = False

        exc_inac_count = exc_ac_count = exc_refra_count = 0
        inh_inac_count = inh_ac_count = inh_refra_count = 0
        for v in g.vertices():
            if vertex_index_map[v] not in inhibitory_nodes:
                if curr_exc_state[v] == exc_S:
                    exc_inac_count += 1
                elif curr_exc_state[v] == exc_I:
                    exc_ac_count += 1
                    newly_exc_transmited[v] = True
                elif curr_exc_state[v] == exc_R:
                    exc_refra_count += 1
                    exc_refractory[v] = True
            else:
                if curr_inh_state[v] == inh_S:
                    inh_inac_count += 1
                elif curr_inh_state[v] == inh_I:
                    inh_ac_count += 1
                    newly_inh_transmited[v] = True
                elif curr_inh_state[v] == inh_R:
                    inh_refra_count += 1
                    inh_refractory[v] = True

        if count == 0 and exc_ac_count == 0 and inh_ac_count == 0:
            vs = list(g.vertices())
            shuffle(vs)
            exc_nodes = [v for v in vs if vertex_index_map[v] not in inhibitory_nodes]
            inh_nodes = [v for v in vs if vertex_index_map[v] in inhibitory_nodes]
            exc_input_nodes = [v for v in vs if vertex_index_map[v] in excitatory_inputs]
            inh_input_nodes = [v for v in vs if vertex_index_map[v] in inhibitory_inputs]
            for i in range(min(20, len(exc_nodes))):
                curr_exc_state[exc_nodes[i]] = exc_I
            for i in range(min(20, len(exc_input_nodes))):
                curr_exc_state[exc_input_nodes[i]] = exc_I
            for i in range(min(20, len(inh_nodes))):
                curr_inh_state[inh_nodes[i]] = inh_I
            for i in range(min(20, len(inh_input_nodes))):
                curr_inh_state[inh_input_nodes[i]] = inh_I

        vs = list(g.vertices())
        shuffle(vs)
        for v in vs:
            if vertex_index_map[v] not in inhibitory_nodes:
                if curr_exc_state[v] == exc_I:
                    if random() < args.r:
                        curr_exc_state[v] = exc_R
                elif curr_exc_state[v] == exc_S:
                    if random() < args.x:
                        curr_exc_state[v] = exc_I
                elif curr_exc_state[v] == exc_R:
                    if random() < args.s:
                        curr_exc_state[v] = exc_S
                    else:
                        ns = list(v.out_neighbors())
                        if ns:
                            w = ns[randint(0, len(ns) - 1)]
                            if curr_exc_state[w] == exc_S:
                                if random() < 0.5:
                                    curr_exc_state[v] = exc_I
                                else:
                                    curr_exc_state[v] = inh_I
            else:
                if curr_inh_state[v] == inh_I:
                    if random() < args.r:
                        curr_inh_state[v] = inh_R
                elif curr_inh_state[v] == inh_S:
                    if random() < args.x:
                        curr_inh_state[v] = inh_I
                    else:
                        ns = list(v.out_neighbors())
                        if ns:
                            w = ns[randint(0, len(ns) - 1)]
                            if curr_inh_state[w] == inh_I:
                                if random() < 0.5:
                                    curr_inh_state[v] = inh_I
                                else:
                                    curr_exc_state[v] = exc_I
                if curr_inh_state[v] == inh_R:
                    if random() < args.s:
                        curr_inh_state[v] = inh_S

        sfdp_layout(g, pos=pos, K=args.K, init_step=args.step, max_iter=1)

        if edges_list_all and count % 2 == 0:
            for i in range(min(5, len(edges_list_all))):
                edge_index = randint(0, len(edges_list_all) - 1)
                e = edges_list_all[edge_index]
                s1, t1 = e.source(), e.target()
                t2 = g.vertex(randint(0, g.num_vertices() - 1))
                if (
                    norm(pos[s1].a - pos[t2].a) <= norm(pos[s1].a - pos[t1].a)
                    and s1 != t2
                    and t1.out_degree() > 1
                    and t2 not in s1.out_neighbors()
                ):
                    g.remove_edge(e)
                    edges_list_all[edge_index] = g.add_edge(s1, t2)

        if args.offscreen and (count % max(1, args.frame_skip) == 0 or count == max_count - 1):
            try:
                fig = plt.figure(figsize=args.figsize, dpi=args.dpi)
                ax = fig.add_subplot(111, projection="3d")
                fig.patch.set_facecolor("white")

                uplift_progress = min(1.0, count / 300.0)
                current_z_pos = [final_z * uplift_progress for final_z in final_z_pos]

                x_pos = x_pos_norm
                y_pos = y_pos_norm
                z_pos = current_z_pos

                # Nodes
                visible_x, visible_y, visible_z = [], [], []
                visible_sizes, visible_alpha = [], []
                for i, v in enumerate(g.vertices()):
                    ce = curr_exc_state[v]
                    ci = curr_inh_state[v]
                    if ce == exc_R or ci == inh_R:
                        node_alpha = 0.8 * max(0.0, 1.0 - (count / 300.0))
                    else:
                        node_alpha = 0.8
                    if node_alpha > 0.05:
                        visible_x.append(x_pos[i])
                        visible_y.append(y_pos[i])
                        visible_z.append(z_pos[i])
                        visible_alpha.append(node_alpha)
                        deg = g.vertex(v).out_degree()
                        base_size = 10 + deg * 2
                        if ce == exc_I or ci == inh_I:
                            visible_sizes.append(base_size * 1.5)
                        else:
                            visible_sizes.append(base_size)

                ax.scatter(
                    visible_x, visible_y, visible_z,
                    c=list(range(len(visible_x))),
                    s=visible_sizes,
                    alpha=visible_alpha,
                    edgecolors="white",
                    linewidth=0.8
                )

                # Active nodes
                exc_active = [i for i, v in enumerate(g.vertices()) if curr_exc_state[v] == exc_I]
                if exc_active:
                    ax.scatter(
                        [x_pos[i] for i in exc_active],
                        [y_pos[i] for i in exc_active],
                        [z_pos[i] for i in exc_active],
                        c=list(range(len(exc_active))),
                        cmap="autumn",
                        s=np.random.uniform(5, 20, len(exc_active)),
                        alpha=0.9,
                        edgecolors="darkred",
                        linewidth=1.5
                    )
                inh_active = [i for i, v in enumerate(g.vertices()) if curr_inh_state[v] == inh_I]
                if inh_active:
                    ax.scatter(
                        [x_pos[i] for i in inh_active],
                        [y_pos[i] for i in inh_active],
                        [z_pos[i] for i in inh_active],
                        c=list(range(len(inh_active))),
                        cmap="summer",
                        s=np.random.uniform(5, 10, len(inh_active)),
                        alpha=0.9,
                        edgecolors="gray",
                        linewidth=1.5
                    )

                # Edges (3D) - restore original visibility
                edges_cur = list(g.edges())
                sub3 = max(1, args.edge_subsample_3d)
                cap = max(1, args.edge_cap)
                plotted = 0
                for i, e in enumerate(edges_cur):
                    if i % sub3 != 0 or plotted >= cap:
                        continue
                    src, dst = e.source(), e.target()
                    si, di = vertex_index_map[src], vertex_index_map[dst]
                    ce_s, ce_d = curr_exc_state[src], curr_exc_state[dst]
                    ci_s, ci_d = curr_inh_state[src], curr_inh_state[dst]

                    xs = [x_pos[si], x_pos[di]]
                    ys = [y_pos[si], y_pos[di]]
                    zs = [z_pos[si], z_pos[di]]

                    # Excitatory edges
                    if ce_s == exc_I or ce_d == exc_I:
                        ax.plot(xs, ys, zs, 'maroon', alpha=0.7, linewidth=1.0, linestyle='-')
                    elif ce_s == exc_R or ce_d == exc_R:
                        ax.plot(xs, ys, zs, 'crimson', alpha=0.5, linewidth=0.7, linestyle='--')
                    else:
                        ax.plot(xs, ys, zs, 'red', alpha=0.25, linewidth=0.5, linestyle='-')
                    plotted += 1

                    # Inhibitory edges (a bit lighter)
                    if ci_s == inh_I or ci_d == inh_I:
                        ax.plot(xs, ys, zs, 'gold', alpha=0.35, linewidth=0.9, linestyle='-')
                    elif ci_s == inh_R or ci_d == inh_R:
                        ax.plot(xs, ys, zs, 'orange', alpha=0.35, linewidth=0.7, linestyle='--')
                    else:
                        ax.plot(xs, ys, zs, 'yellow', alpha=0.2, linewidth=0.4, linestyle='-')

                # 2D projection (XY) - subtle
                sub2 = max(1, args.edge_subsample_2d)
                plotted2 = 0
                for i, e in enumerate(edges_cur):
                    if i % sub2 != 0 or plotted2 >= cap // 2:
                        continue
                    src, dst = e.source(), e.target()
                    si, di = vertex_index_map[src], vertex_index_map[dst]
                    ce_s, ce_d = curr_exc_state[src], curr_exc_state[dst]
                    ci_s, ci_d = curr_inh_state[src], curr_inh_state[dst]
                    xs = [x_pos[si], x_pos[di]]
                    ys = [y_pos[si], y_pos[di]]
                    if ce_s == exc_I or ce_d == exc_I:
                        ax.plot(xs, ys, 'maroon', alpha=0.25, linewidth=0.6, zorder=0)
                    elif ci_s == inh_I or ci_d == inh_I:
                        ax.plot(xs, ys, 'gold', alpha=0.15, linewidth=0.5, zorder=0)
                    plotted2 += 1

                if frame_limits is None:
                    pad = 0.1
                    frame_limits = (-pad, 1.0 + pad, -pad, 1.0 + pad, -pad, 1.0 + pad)
                ax.set_xlim(*frame_limits[:2])
                ax.set_ylim(*frame_limits[2:4])
                ax.set_zlim(*frame_limits[4:6])

                ax.set_title(
                    f"{network_name} - Frame {count}\n"
                    f"Exc: S={exc_inac_count} I={exc_ac_count} R={exc_refra_count} | "
                    f"Inh: S={inh_inac_count} I={inh_ac_count} R={inh_refra_count}",
                    fontsize=12,
                    fontweight="bold",
                )

                fname = os.path.join(frames_dir, f"frame_{count:04d}.png")
                plt.savefig(fname, dpi=args.dpi, bbox_inches="tight", facecolor="white")
                plt.close(fig)
                print(f"Saved frame {count:04d}")
            except Exception as e:
                print(f"Error saving frame {count}: {e}")
                import traceback

                traceback.print_exc()

        for v in g.vertices():
            prev_exc_state[v] = curr_exc_state[v]
            prev_inh_state[v] = curr_inh_state[v]

        count += 1

    print(f"Finished {network_name}")

    if args.offscreen and args.make_video:
        mp4 = os.path.join(args.frames_root, f"{network_name}.mp4")
        cmd = [
            "ffmpeg", "-y", "-framerate", str(args.fps),
            "-i", os.path.join(frames_dir, "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", mp4,
        ]
        try:
            import subprocess
            subprocess.run(cmd, check=True)
        except Exception as e:
            print(f"ffmpeg failed: {e}")

    if args.offscreen and args.make_gif:
        gif = os.path.join(args.frames_root, f"{network_name}_3D_ani.gif")
        cmd = [
            "convert", "-delay", str(int(100.0 / max(1, args.fps))),
            "-loop", "0", os.path.join(frames_dir, "frame_*.png"),
            "-scale", "800x800", "-coalesce", "-fuzz", "5%", "-layers", "Optimize", gif,
        ]
        try:
            import subprocess
            subprocess.run(cmd, check=True)
        except Exception as e:
            print(f"convert failed: {e}")


def main():
    args = parse_args()
    models = args.models if args.models else [args.model]
    for m in models:
        try:
            animate_single(m, args)
        except Exception as e:
            print(f"[ERROR] {m}: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()