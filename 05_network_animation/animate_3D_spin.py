#!/usr/bin/env python3

"""
3D Combined Network animation using graph-tool and matplotlib.
Reads network structure from gt/params/<model> CSV/JSON files.

Spinning camera with visible dynamic rewiring, using real cortical/thalamic layers
parsed from node_id/component.
"""

import argparse
import csv
import json
import os
import sys
from collections import deque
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
        description="Generate 3D SIRS network animation with spinning camera, visible rewiring, and real layer structure.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model selection
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument("--model", type=str, help="Single model name (e.g. C2T)")
    model_group.add_argument("--models", nargs="+", type=str, help="List of model names")

    # Paths
    parser.add_argument("--params-root", type=str, default="gt/params")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--frames-root", type=str, default="./frames")

    # Animation
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--offscreen", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--frame-skip", type=int, default=1)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--figsize", type=float, nargs=2, default=(15, 15))

    # Camera
    parser.add_argument("--rotate-speed", type=float, default=0.4, help="Degrees per frame")
    parser.add_argument("--elev", type=float, default=25, help="Elevation angle (degrees)")

    # Layout
    parser.add_argument("--K", type=float, default=0.6, help="Preferred edge length (for mild relaxation)")
    parser.add_argument("--step", type=float, default=0.002, help="Layout step")
    parser.add_argument("--layout-iter", type=int, default=1, help="sfdp iterations per frame (smaller = looser)")

    # Rewiring
    parser.add_argument("--rewire-every", type=int, default=2, help="Rewire every N frames")
    parser.add_argument("--rewire-iter", type=int, default=8, help="Number of edge rewires per step")
    parser.add_argument("--highlight-frames", type=int, default=6, help="Frames to highlight newly rewired edges")

    # SIRS
    parser.add_argument("--x", type=float, default=0.001)
    parser.add_argument("--r", type=float, default=0.1)
    parser.add_argument("--s", type=float, default=0.01)

    # Layer layout
    parser.add_argument(
        "--layer-jitter",
        type=float,
        default=0.02,
        help="Amount of random jitter within each layer (0 = flat planes)",
    )
    parser.add_argument(
        "--layer-order",
        type=str,
        nargs="+",
        default=["L1", "L23", "L4", "L5", "L6", "Th", "Other"],
        help="Layer order from top (Z~1) to bottom (Z~0)",
    )

    # Edge drawing
    parser.add_argument("--edge-subsample-3d", type=int, default=1)
    parser.add_argument("--edge-subsample-2d", type=int, default=1)
    parser.add_argument("--edge-cap", type=int, default=120000)

    # Seeding
    parser.add_argument("--seed", type=int, default=42)

    # Post-processing
    parser.add_argument(
        "--make-video",
        action="store_true",
        default=False,
        help="Create MP4 via ffmpeg after frames (optional)",
    )
    parser.add_argument(
        "--make-gif",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Create GIF via ImageMagick after frames (default; use --no-make-gif to skip)",
    )
    parser.add_argument("--fps", type=int, default=10)

    return parser.parse_args()


def extract_layer(node_id: str, component: str) -> str:
    """Extract cortical/thalamic layer from node_id or component."""
    s = f"{node_id}_{component}"

    # Cortical layers
    if "_L1_" in s:
        return "L1"
    if "_L23_" in s:
        return "L23"
    if "_L4_" in s:
        return "L4"
    if "_L5_" in s:
        return "L5"
    if "_L6_" in s:
        return "L6"

    # Thalamic populations
    thalamic_patterns = ["TCR_", "TCRc_", "TCRm_", "TCRil_", "nRT_", "nRTc_", "nRTm_", "nRTil_"]
    for pattern in thalamic_patterns:
        if pattern in s:
            return "Th"

    return "Other"


def load_network_data(network_name: str, data_dir: str):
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

    total_v = num_nodes + num_input_nodes
    g = price_network(total_v, directed=False)

    # Node mapping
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
    # Add edges
    for edge_info in edges_data:
        source_id = edge_info["source"]
        target_id = edge_info["target"]
        if source_id in node_id_to_index and target_id in node_id_to_index:
            source_idx = node_id_to_index[source_id]
            target_idx = node_id_to_index[target_id]
            if source_idx != target_idx:
                g.add_edge(source_idx, target_idx)

    # Input mappings
    input_id_to_index = {}
    for i, node_info in enumerate(input_nodes_data):
        if i >= num_input_nodes:
            break
        input_id_to_index[node_info["component"]] = i + num_nodes

    inhibitory_inputs = set()
    excitatory_inputs = set()
    for node_info in input_nodes_data:
        cid = node_info["component"]
        if cid in input_id_to_index:
            v_idx_in = input_id_to_index[cid]
            if node_info["type"] == "Inh":
                inhibitory_inputs.add(v_idx_in)
            elif node_info["type"] == "Exc":
                excitatory_inputs.add(v_idx_in)

    # Add input edges
    for input_edge_info in input_edges_data:
        source_id = input_edge_info["source"]
        target_id = input_edge_info["target"]
        if source_id in input_id_to_index and target_id in node_id_to_index:
            source_idx = input_id_to_index[source_id]
            target_idx = node_id_to_index[target_id]
            g.add_edge(source_idx, target_idx)

    print(f"Graph: {g.num_vertices()} vertices, {g.num_edges()} edges")

    # Layout
    pos = sfdp_layout(g, K=args.K, cooling_step=0.99, C=100, mu=0.2, multilevel=True, R=20, gamma=1)

    # States
    curr_exc_state = g.new_vertex_property("vector<double>")
    prev_exc_state = g.new_vertex_property("vector<double>")
    curr_inh_state = g.new_vertex_property("vector<double>")
    prev_inh_state = g.new_vertex_property("vector<double>")

    # Normalized positions
    x_pos_2d_vals = [pos[v][0] for v in g.vertices()]
    y_pos_2d_vals = [pos[v][1] for v in g.vertices()]

    if max(x_pos_2d_vals) != min(x_pos_2d_vals):
        x_pos_norm = [(x - min(x_pos_2d_vals)) / (max(x_pos_2d_vals) - min(x_pos_2d_vals)) for x in x_pos_2d_vals]
    else:
        x_pos_norm = [0.5] * len(x_pos_2d_vals)
    if max(y_pos_2d_vals) != min(y_pos_2d_vals):
        y_pos_norm = [(y - min(y_pos_2d_vals)) / (max(y_pos_2d_vals) - min(y_pos_2d_vals)) for y in y_pos_2d_vals]
    else:
        y_pos_norm = [0.5] * len(y_pos_2d_vals)

    # Real layer assignment
    node_layers_list = []
    for i, node_info in enumerate(nodes_data):
        if i >= num_nodes:
            break
        layer = extract_layer(
            node_info.get("node_id", ""),
            node_info.get("component", ""),
        )
        node_layers_list.append(layer)

    layer_order_list = args.layer_order
    present_layers_set = sorted(
        set(node_layers_list),
        key=lambda x: layer_order_list.index(x) if x in layer_order_list else 999,
    )
    # Also include any layers found in inputs
    for node_info in input_nodes_data:
        lyr_in = extract_layer(node_info.get("component", ""), node_info.get("component", ""))
        if lyr_in not in present_layers_set:
            present_layers_set.append(lyr_in)
    num_layers_present = len(present_layers_set)
    layer_to_z_map = {}
    for i, lyr in enumerate(present_layers_set):
        if num_layers_present > 1:
            z = 1.0 - (i / (num_layers_present - 1.0))
        else:
            z = 0.5
        layer_to_z_map[lyr] = z

    final_z_pos_all = [0.5] * total_v
    for i in range(min(num_nodes, len(node_layers_list))):
        lyr = node_layers_list[i]
        z_base = layer_to_z_map.get(lyr, 0.5)
        jitter = (random() - 0.5) * args.layer_jitter
        final_z_pos_all[i] = float(np.clip(z_base + jitter, 0.0, 1.0))
    for j in range(num_input_nodes):
        v_idx = num_nodes + j
        if v_idx >= total_v:
            break
        info = input_nodes_data[j] if j < len(input_nodes_data) else {}
        lyr_in = extract_layer(info.get("component", ""), info.get("component", ""))
        z_base = layer_to_z_map.get(lyr_in, 0.5)
        jitter = (random() - 0.5) * args.layer_jitter * 0.6
        final_z_pos_all[v_idx] = float(np.clip(z_base + jitter, 0.0, 1.0))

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
    new_edge_history = {}

    if args.offscreen:
        os.makedirs(args.frames_root, exist_ok=True)
        os.makedirs(frames_dir, exist_ok=True)

    count = 0
    frame_limits = None
    max_count = args.max_frames

    while count < max_count:
        exc_inac_count = exc_ac_count = exc_refra_count = 0
        inh_inac_count = inh_ac_count = inh_refra_count = 0
        for v in g.vertices():
            vi = vertex_index_map[v]
            if vi >= num_nodes:
                ce_v = curr_exc_state[v]
                ci_v = curr_inh_state[v]
                if ce_v == exc_S:
                    exc_inac_count += 1
                elif ce_v == exc_I:
                    exc_ac_count += 1
                elif ce_v == exc_R:
                    exc_refra_count += 1
                if ci_v == inh_S:
                    inh_inac_count += 1
                elif ci_v == inh_I:
                    inh_ac_count += 1
                elif ci_v == inh_R:
                    inh_refra_count += 1
                continue
            if vi not in inhibitory_nodes:
                if curr_exc_state[v] == exc_S:
                    exc_inac_count += 1
                elif curr_exc_state[v] == exc_I:
                    exc_ac_count += 1
                elif curr_exc_state[v] == exc_R:
                    exc_refra_count += 1
            else:
                if curr_inh_state[v] == inh_S:
                    inh_inac_count += 1
                elif curr_inh_state[v] == inh_I:
                    inh_ac_count += 1
                elif curr_inh_state[v] == inh_R:
                    inh_refra_count += 1

        if count == 0 and exc_ac_count == 0 and inh_ac_count == 0:
            vs_init = list(g.vertices())
            shuffle(vs_init)
            exc_nodes_list = [v for v in vs_init if vertex_index_map[v] < num_nodes and vertex_index_map[v] not in inhibitory_nodes]
            inh_nodes_list = [v for v in vs_init if vertex_index_map[v] < num_nodes and vertex_index_map[v] in inhibitory_nodes]
            exc_input_list = [v for v in vs_init if vertex_index_map[v] in excitatory_inputs]
            inh_input_list = [v for v in vs_init if vertex_index_map[v] in inhibitory_inputs]
            for i in range(min(20, len(exc_nodes_list))):
                curr_exc_state[exc_nodes_list[i]] = exc_I
            for i in range(min(20, len(exc_input_list))):
                curr_exc_state[exc_input_list[i]] = exc_I
            for i in range(min(20, len(inh_nodes_list))):
                curr_inh_state[inh_nodes_list[i]] = inh_I
            for i in range(min(20, len(inh_input_list))):
                curr_inh_state[inh_input_list[i]] = inh_I

        vs_up = list(g.vertices())
        shuffle(vs_up)
        for v in vs_up:
            vi = vertex_index_map[v]
            if vi >= num_nodes:
                if curr_exc_state[v] == exc_I:
                    if random() < args.r:
                        curr_exc_state[v] = exc_R
                elif curr_exc_state[v] == exc_S:
                    if random() < args.x:
                        curr_exc_state[v] = exc_I
                elif curr_exc_state[v] == exc_R:
                    if random() < args.s:
                        curr_exc_state[v] = exc_S
                if curr_inh_state[v] == inh_I:
                    if random() < args.r:
                        curr_inh_state[v] = inh_R
                elif curr_inh_state[v] == inh_S:
                    if random() < args.x:
                        curr_inh_state[v] = inh_I
                elif curr_inh_state[v] == inh_R:
                    if random() < args.s:
                        curr_inh_state[v] = inh_S
                continue
            if vi not in inhibitory_nodes:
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

        if args.layout_iter > 0:
            sfdp_layout(
                g,
                pos=pos,
                K=args.K,
                init_step=args.step,
                max_iter=args.layout_iter,
                multilevel=False,
                cooling_step=0.95,
            )

        if edges_list_all and count % max(1, args.rewire_every) == 0:
            rew_count = min(args.rewire_iter, len(edges_list_all))
            for _ in range(rew_count):
                try:
                    ei = randint(0, len(edges_list_all) - 1)
                    e = edges_list_all[ei]
                    s1 = e.source()
                    t1 = e.target()
                    t2 = g.vertex(randint(0, g.num_vertices() - 1))
                    if (
                        norm(pos[s1].a - pos[t2].a) <= norm(pos[s1].a - pos[t1].a) * 1.2
                        and s1 != t2
                        and t1.out_degree() > 1
                        and t2 not in s1.out_neighbors()
                    ):
                        g.remove_edge(e)
                        new_e = g.add_edge(s1, t2)
                        edges_list_all[ei] = new_e
                        key_n1 = (int(s1), int(t2))
                        key_n2 = (int(t2), int(s1))
                        new_edge_history[key_n1] = 0
                        new_edge_history[key_n2] = 0
                except Exception:
                    pass

        to_remove_hist = []
        for k, age in list(new_edge_history.items()):
            na = age + 1
            if na > args.highlight_frames:
                to_remove_hist.append(k)
            else:
                new_edge_history[k] = na
        for k in to_remove_hist:
            new_edge_history.pop(k, None)

        if args.offscreen and (count % max(1, args.frame_skip) == 0 or count == max_count - 1):
            try:
                fig = plt.figure(figsize=args.figsize, dpi=args.dpi)
                ax = fig.add_subplot(111, projection="3d")
                fig.patch.set_facecolor("white")

                z_pos_arr = final_z_pos_all
                x_pos_arr = x_pos_norm
                y_pos_arr = y_pos_norm

                vxn, vyn, vzn, vsn, van = [], [], [], [], []
                for i, v in enumerate(g.vertices()):
                    ce = curr_exc_state[v]
                    ci = curr_inh_state[v]
                    if ce == exc_R or ci == inh_R:
                        van.append(0.75)
                    else:
                        van.append(0.85)
                    vxn.append(x_pos_arr[i])
                    vyn.append(y_pos_arr[i])
                    vzn.append(z_pos_arr[i])
                    degv = g.vertex(v).out_degree()
                    bsz = 9 + degv * 1.8
                    if ce == exc_I or ci == inh_I:
                        vsn.append(bsz * 1.4)
                    else:
                        vsn.append(bsz)

                ax.scatter(vxn, vyn, vzn, c=list(range(len(vxn))), s=vsn, alpha=van, edgecolors="white", linewidth=0.6)

                edges_cur_list = list(g.edges())
                sub3 = max(1, args.edge_subsample_3d)
                cap_e = max(1, args.edge_cap)
                pe = 0
                for i, e in enumerate(edges_cur_list):
                    if i % sub3 != 0 or pe >= cap_e:
                        continue
                    src_e, dst_e = e.source(), e.target()
                    si_e = vertex_index_map[src_e]
                    di_e = vertex_index_map[dst_e]
                    ce_se = curr_exc_state[src_e]
                    ce_de = curr_exc_state[dst_e]
                    ci_se = curr_inh_state[src_e]
                    ci_de = curr_inh_state[dst_e]
                    xse = [x_pos_arr[si_e], x_pos_arr[di_e]]
                    yse = [y_pos_arr[si_e], y_pos_arr[di_e]]
                    zse = [z_pos_arr[si_e], z_pos_arr[di_e]]
                    k1 = (int(src_e), int(dst_e))
                    k2 = (int(dst_e), int(src_e))
                    is_new_e = k1 in new_edge_history or k2 in new_edge_history
                    if is_new_e:
                        age_e = new_edge_history.get(k1, new_edge_history.get(k2, args.highlight_frames))
                        fade_e = 1.0 - (age_e / max(1.0, float(args.highlight_frames)))
                        ax.plot(xse, yse, zse, "cyan", alpha=0.9 * fade_e, linewidth=1.6)
                    else:
                        if ce_se == exc_I or ce_de == exc_I:
                            ax.plot(xse, yse, zse, "maroon", alpha=0.55, linewidth=0.8)
                        elif ci_se == inh_I or ci_de == inh_I:
                            ax.plot(xse, yse, zse, "gold", alpha=0.28, linewidth=0.7)
                        else:
                            ax.plot(xse, yse, zse, "gray", alpha=0.16, linewidth=0.4)
                    pe += 1

                azim_c = (count * args.rotate_speed) % 360
                ax.view_init(elev=args.elev, azim=azim_c)

                if frame_limits is None:
                    pad_f = 0.1
                    frame_limits = (-pad_f, 1.0 + pad_f, -pad_f, 1.0 + pad_f, -pad_f, 1.0 + pad_f)
                ax.set_xlim(frame_limits[0], frame_limits[1])
                ax.set_ylim(frame_limits[2], frame_limits[3])
                ax.set_zlim(frame_limits[4], frame_limits[5])

                ax.set_title(
                    f"{network_name} - Frame {count} | Rewiring: every {args.rewire_every}f ({args.rewire_iter}/step)\n"
                    f"Exc: S={exc_inac_count} I={exc_ac_count} R={exc_refra_count} | "
                    f"Inh: S={inh_inac_count} I={inh_ac_count} R={inh_refra_count}",
                    fontsize=11,
                    fontweight="bold",
                )

                fname_f = os.path.join(frames_dir, f"frame_{count:04d}.png")
                plt.savefig(fname_f, dpi=args.dpi, bbox_inches="tight", facecolor="white")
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
        mp4_path = os.path.join(args.frames_root, f"{network_name}.mp4")
        cmd_v = [
            "ffmpeg",
            "-y",
            "-framerate",
            str(args.fps),
            "-i",
            os.path.join(frames_dir, "frame_%04d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            mp4_path,
        ]
        try:
            import subprocess

            subprocess.run(cmd_v, check=True)
            print(f"Created {mp4_path}")
        except Exception as e:
            print(f"ffmpeg failed: {e}")

    if args.offscreen and args.make_gif:
        gif_path = os.path.join(args.frames_root, f"{network_name}_3D_spin.gif")
        cmd_g = [
            "convert",
            "-delay",
            str(int(100.0 / max(1, args.fps))),
            "-loop",
            "0",
            os.path.join(frames_dir, "frame_*.png"),
            "-scale",
            "800x800",
            "-coalesce",
            "-fuzz",
            "5%",
            "-layers",
            "Optimize",
            gif_path,
        ]
        try:
            import subprocess

            subprocess.run(cmd_g, check=True)
            print(f"Created {gif_path}")
        except Exception as e:
            print(f"convert failed: {e}")


def main():
    args = parse_args()
    models_list = args.models if args.models else [args.model]
    for m in models_list:
        try:
            animate_single(m, args)
        except Exception as e:
            print(f"[ERROR] {m}: {e}")
            import traceback

            traceback.print_exc()


if __name__ == "__main__":
    main()