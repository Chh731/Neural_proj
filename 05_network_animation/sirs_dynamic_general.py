#!/usr/bin/env python3

"""
Combined Network animation using graph-tool and matplotlib.
This script creates an animated visualization of neural networks showing both
dynamic network topology changes and node state transitions (SIRS model).
Usage:
python sirs_dynamic_general.py \
  --networks network_name \
  --x 0.008 --r-prob 0.5 --s-prob 0.02 \
  --max-frames 600 --fps 15 \
  --make-video \
  --out-dir ./outputs

python sirs_dynamic_general.py \
  --data-dir /path/to/gt/params \
  --networks net1 net2 net3 \
  --save-every 10
"""
import os
import argparse
import json
import subprocess
import sys
from pathlib import Path
from random import randint, shuffle, random

from networkx import edges

os.environ["OMP_WAIT_POLICY"] = "active"
os.environ["OMP_NUM_THREADS"] = "12"

import gi

gi.require_version("Gtk", "3.0")

import numpy as np
from graph_tool.all import *
from numpy.linalg import norm

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.switch_backend("cairo")

import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# SIRS default parameters
DEFAULT_X = 0.004  # spontaneous outbreak probability (S -> I)
DEFAULT_R = 0.4    # recovery probability (I -> R)
DEFAULT_S = 0.04   # loss of immunity probability (R -> S)

# Layout defaults
DEFAULT_STEP = 0.005
DEFAULT_K = 0.5
DEFAULT_C = 100.0
DEFAULT_COOLING = 0.99
DEFAULT_MULTILEVEL = True
DEFAULT_R_LAYOUT = 20
DEFAULT_GAMMA = 1.0

# Animation defaults
DEFAULT_MAX_FRAMES = 300
DEFAULT_SAVE_EVERY = 5
DEFAULT_REWIRE_EVERY = 2
DEFAULT_REWIRE_COUNT = 1000
DEFAULT_DPI = 200
DEFAULT_FPS = 10
DEFAULT_MAX_EDGES_PLOT = 5_000_000

from network_utils import state_to_rgba

def run_network(
    network_name: str,
    data_dir: Path,
    out_dir: Path,
    no_offscreen: bool = False,
    max_frames: int = DEFAULT_MAX_FRAMES,
    save_every: int = DEFAULT_SAVE_EVERY,
    rewire_every: int = DEFAULT_REWIRE_EVERY,
    rewire_count: int = DEFAULT_REWIRE_COUNT,
    dpi: int = DEFAULT_DPI,
    fps: int = DEFAULT_FPS,
    max_edges_plot: int = DEFAULT_MAX_EDGES_PLOT,
    step: float = DEFAULT_STEP,
    K: float = DEFAULT_K,
    C: float = DEFAULT_C,
    cooling_step: float = DEFAULT_COOLING,
    multilevel: bool = DEFAULT_MULTILEVEL,
    R_layout: int = DEFAULT_R_LAYOUT,
    gamma: float = DEFAULT_GAMMA,
    x: float = DEFAULT_X,
    r_prob: float = DEFAULT_R,
    s_prob: float = DEFAULT_S,
    show_plotted_counts: bool = False,
    make_video: bool = False,
    make_gif: bool = True,
):
    logger.info(f"Loading network: {network_name}")
    try:
        from network_builder import build_network
        from network_utils import (
            exc_S, exc_I, exc_R, inh_S, inh_I, inh_R,
            cmap_S, cmap_I, cmap_R
        )
        cmap_S = plt.get_cmap("tab20c")
        cmap_I = plt.get_cmap("coolwarm")
        cmap_R = plt.get_cmap("viridis")

        exc_S = list(cmap_S(0.1))[:4]
        exc_I = list(cmap_I(0.8))[:4]
        exc_R = list(cmap_R(0.2))[:4]
        inh_S = list(cmap_S(0.9))[:4]
        inh_I = list(cmap_I(0.2))[:4]
        inh_R = list(cmap_R(0.8))[:4] 
        
        network = build_network(network_name, str(data_dir))
        g = network.graph

        num_nodes = network.num_nodes
        excitation_nodes = network.excitation_nodes
        inhibitory_nodes = network.inhibitory_nodes
        excitatory_inputs = network.excitatory_inputs
        inhibitory_inputs = network.inhibitory_inputs

        # Use sets for fast lookups
        exc_nodes_set = set(excitation_nodes) if excitation_nodes is not None else set()
        inh_nodes_set = set(inhibitory_nodes) if inhibitory_nodes is not None else set()
        exc_inputs_set = (
            set(excitatory_inputs) if excitatory_inputs is not None else set()
        )
        inh_inputs_set = (
            set(inhibitory_inputs) if inhibitory_inputs is not None else set()
        )

        # Generate layout
        pos = sfdp_layout(
            g,
            K=K,
            cooling_step=cooling_step,
            C=C,
            multilevel=multilevel,
            R=R_layout,
            gamma=gamma,
        )

        # State properties
        ini_exc_state = g.new_vp("vector<double>")
        ini_inh_state = g.new_vp("vector<double>")
        curr_exc_state = g.new_vp("vector<double>")
        curr_inh_state = g.new_vp("vector<double>")
        newly_exc_transmited = g.new_vp("bool")
        newly_inh_transmited = g.new_vp("bool")
        newly_exc_to_S = g.new_vp("bool")
        newly_inh_to_S = g.new_vp("bool")
        exc_refractory = g.new_vp("bool")
        inh_refractory = g.new_vp("bool")

        for v in g.vertices():
            ini_exc_state[v] = curr_exc_state[v] = exc_S
            ini_inh_state[v] = curr_inh_state[v] = inh_S
            newly_exc_transmited[v] = False
            newly_inh_transmited[v] = False
            newly_exc_to_S[v] = False
            newly_inh_to_S[v] = False
            exc_refractory[v] = False
            inh_refractory[v] = False

        exc_si_edges = set()
        inh_si_edges = set()

        offscreen = not no_offscreen
        network_frames_dir = out_dir / network_name
        if offscreen:
            network_frames_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Frames will be saved to: {network_frames_dir}")

        count = 0
        all_x_positions = []
        all_y_positions = []
        vertex_index_map = {v: i for i, v in enumerate(g.vertices())}

        def update_state():
            nonlocal count, all_x_positions, all_y_positions
            newly_exc_transmited.a = False
            newly_inh_transmited.a = False
            exc_refractory.a = False
            inh_refractory.a = False

            exc_inactive = exc_active = exc_refr = 0
            inh_inactive = inh_active = inh_refr = 0

            for v in g.vertices():
                v_idx = vertex_index_map[v]
                is_exc = (v_idx in exc_nodes_set) or (v_idx in exc_inputs_set)
                is_inh = (v_idx in inh_nodes_set) or (v_idx in inh_inputs_set)
                if is_exc:
                    st = curr_exc_state[v]
                    if np.allclose(st, exc_I):
                        exc_active += 1
                        newly_exc_transmited[v] = True
                    elif np.allclose(st, exc_R):
                        exc_refr += 1
                    else:
                        exc_inactive += 1

                if is_inh:
                    st = curr_inh_state[v]
                    if np.allclose(st, inh_I):
                        inh_active += 1
                        newly_inh_transmited[v] = True
                    elif np.allclose(st, inh_R):
                        inh_refr += 1
                    else:
                        inh_inactive += 1

            if count == 0 and exc_active == 0 and inh_active == 0:
                vs_list = list(g.vertices())
                shuffle(vs_list)
                exc_candidates = [v for v in vs_list if vertex_index_map[v] in exc_nodes_set]
                exc_in_candidates = [v for v in vs_list if vertex_index_map[v] in exc_inputs_set]
                inh_candidates = [v for v in vs_list if vertex_index_map[v] in inh_nodes_set]
                inh_in_candidates = [v for v in vs_list if vertex_index_map[v] in inh_inputs_set]

                for v in vs_list[:50]:
                    v_idx = vertex_index_map[v]
                    if (v_idx in exc_nodes_set) or (v_idx in exc_inputs_set):
                        curr_exc_state[v] = exc_I
                        break
                for v in vs_list[50:100]:
                    v_idx = vertex_index_map[v]
                    if (v_idx in inh_nodes_set) or (v_idx in inh_inputs_set):
                        curr_inh_state[v] = inh_I
                        break

            vs_list = list(g.vertices())
            shuffle(vs_list)
            for v in vs_list:
                v_idx = vertex_index_map[v]
                is_exc = (v_idx in exc_nodes_set) or (v_idx in exc_inputs_set)
                is_inh = (v_idx in inh_nodes_set) or (v_idx in inh_inputs_set)

                if is_exc:
                    st = curr_exc_state[v]
                    if np.allclose(st, exc_I):
                        if random() < r_prob:
                            curr_exc_state[v] = exc_R
                    elif np.allclose(st, exc_S):
                        if random() < x:
                            curr_exc_state[v] = exc_I
                            newly_exc_transmited[v] = True
                        else:
                            ns = list(v.out_neighbors())
                            if len(ns) > 0:
                                w = ns[randint(0, len(ns) - 1)]
                                if np.allclose(curr_exc_state[w], exc_I):
                                    curr_exc_state[v] = exc_I
                                    newly_exc_transmited[v] = True
                                    exc_si_edges.add((w, v))

                    else:
                        if random() < s_prob:
                            curr_exc_state[v] = exc_S
                            newly_exc_to_S[v] = True
                    if np.allclose(curr_exc_state[v], exc_R):
                        exc_refractory[v] = True

                if is_inh:
                    st = curr_inh_state[v]
                    if np.allclose(st, inh_I):
                        if random() < r_prob:
                            curr_inh_state[v] = inh_R
                    elif np.allclose(st, inh_S):
                        if random() < x:
                            curr_inh_state[v] = inh_I
                            newly_inh_transmited[v] = True
                        else:
                            ns = list(v.out_neighbors())
                            if len(ns) > 0:
                                w = ns[randint(0, len(ns) - 1)]
                                if np.allclose(curr_inh_state[w], inh_I):
                                    curr_inh_state[v] = inh_I
                                    newly_inh_transmited[v] = True
                                    inh_si_edges.add((w, v))
                    else:
                        if random() < s_prob:
                            curr_inh_state[v] = inh_S
                            newly_inh_to_S[v] = True
                    if np.allclose(curr_inh_state[v], inh_R):
                        inh_refractory[v] = True

            sfdp_layout(g, pos=pos, K=K, init_step=step, max_iter=1)

            edges = list(g.edges())
            if edges and count % rewire_every == 0 and rewire_count > 0:
                edge_indices = [
                    randint(0, len(edges) - 1) for _ in range(min(rewire_count, len(edges)))
                ]
                for ei in edge_indices:
                    if ei >= len(edges):
                        continue
                    e = edges[ei]
                    s1, t1 = e
                    t2 = g.vertex(randint(0, g.num_vertices() - 1))
                    try:
                        if (
                            norm(pos[s1].a - pos[t2].a) <= norm(pos[s1].a - pos[t1].a)
                            and s1 != t2
                            and t1.out_degree() > 0
                            and t2 not in s1.out_neighbors()
                        ):
                            g.remove_edge(e)
                            new_e = g.add_edge(s1, t2)
                            edges[ei] = new_e
                    except Exception:
                        continue

            if offscreen and (count % save_every == 0 or count == max_frames - 1):
                try:
                    fig, ax = plt.subplots(1, 1, figsize=(12, 12), dpi=dpi)
                    fig.patch.set_facecolor("white")

                    x_pos_list = [pos[v][0] for v in g.vertices()]
                    y_pos_list = [pos[v][1] for v in g.vertices()]
                    colors, sizes = [], []
                    for v in g.vertices():
                        v_idx = vertex_index_map[v]
                        deg = v.out_degree() + v.in_degree()
                        is_exc = (v_idx in excitation_nodes) or (v_idx in excitatory_inputs)
                        is_inh = (v_idx in inhibitory_nodes) or (v_idx in inhibitory_inputs)
                        
                        if is_exc:
                            exc_state = ini_exc_state[v]
                            colors.append(state_to_rgba(exc_state))
                            sizes.append(15 + deg * 2.5)
                        elif is_inh:  
                            inh_state = ini_inh_state[v]
                            colors.append(state_to_rgba(inh_state))
                            sizes.append(10 + deg * 1.5)
                    ax.scatter(x_pos_list, y_pos_list, c=colors, s=sizes, alpha=0.9, edgecolors='white', linewidth=0.5)
                                                      

                    exc_s_x, exc_s_y, exc_s_s, exc_s_c = [], [], [], []
                    exc_i_x, exc_i_y, exc_i_s, exc_i_c = [], [], [], []
                    exc_r_x, exc_r_y, exc_r_s, exc_r_c = [], [], [], []
                    inh_s_x, inh_s_y, inh_s_s, inh_s_c = [], [], [], []
                    inh_i_x, inh_i_y, inh_i_s, inh_i_c = [], [], [], []
                    inh_r_x, inh_r_y, inh_r_s, inh_r_c = [], [], [], []

                    for v in g.vertices():
                        v_idx = vertex_index_map[v]
                        deg = v.out_degree() + v.in_degree()
                        is_ex = (v_idx in exc_nodes_set) or (v_idx in exc_inputs_set)
                        is_inh = (v_idx in inh_nodes_set) or (v_idx in inh_inputs_set)
                        if is_ex:
                            st = curr_exc_state[v]
                            if np.allclose(st, exc_I):
                                exc_i_x.append(pos[v][0]); exc_i_y.append(pos[v][1])
                                exc_i_s.append(25 + deg * 2.5); exc_i_c.append(state_to_rgba(st))
                            elif np.allclose(st, exc_R):
                                exc_r_x.append(pos[v][0]); exc_r_y.append(pos[v][1])
                                exc_r_s.append(15 + deg * 1.5); exc_r_c.append(state_to_rgba(st))
                            else:
                                exc_s_x.append(pos[v][0]); exc_s_y.append(pos[v][1])
                                exc_s_s.append(5 + deg * 0.5); exc_s_c.append(state_to_rgba(st))
                        elif is_inh:
                            st = curr_inh_state[v]
                            if np.allclose(st, inh_I):
                                inh_i_x.append(pos[v][0]); inh_i_y.append(pos[v][1])
                                inh_i_s.append(25 + deg * 2.5); inh_i_c.append(state_to_rgba(st))
                            elif np.allclose(st, inh_R):
                                inh_r_x.append(pos[v][0]); inh_r_y.append(pos[v][1])
                                inh_r_s.append(15 + deg * 1.5); inh_r_c.append(state_to_rgba(st))
                            else:
                                inh_s_x.append(pos[v][0]); inh_s_y.append(pos[v][1])
                                inh_s_s.append(5 + deg * 0.5); inh_s_c.append(state_to_rgba(st))

                    if exc_i_x: ax.scatter(exc_i_x, exc_i_y, c=exc_i_c, s=exc_i_s, alpha=0.9, edgecolors="white", lw=0.5, label='Active Excitatory (I)', zorder=3)
                    if exc_r_x: ax.scatter(exc_r_x, exc_r_y, c=exc_r_c, s=exc_r_s, alpha=0.7, edgecolors="white", lw=0.5, label='Refractory Excitatory (R)', zorder=2)
                    if exc_s_x: ax.scatter(exc_s_x, exc_s_y, c=exc_s_c, s=exc_s_s, alpha=0.5, edgecolors="white", lw=0.5, label='Inactive Excitatory (S)', zorder=1)
                    if inh_i_x: ax.scatter(inh_i_x, inh_i_y, c=inh_i_c, s=inh_i_s, alpha=0.9, edgecolors="white", lw=0.5, label='Active Inhibitory (I)', zorder=3)
                    if inh_r_x: ax.scatter(inh_r_x, inh_r_y, c=inh_r_c, s=inh_r_s, alpha=0.7, edgecolors="white", lw=0.5, label='Refractory Inhibitory (R)', zorder=2)
                    if inh_s_x: ax.scatter(inh_s_x, inh_s_y, c=inh_s_c, s=inh_s_s, alpha=0.5, edgecolors="white", lw=0.5, label='Inactive Inhibitory (S)', zorder=1)
                    
                    ax.set_facecolor("white")
                    ax.legend(loc="upper right", framealpha=0.8, fontsize=8)

                    edges_list = list(g.edges())
                    # Count TOTAL edge types
                    total_ee = total_ei = total_ie = total_ii = 0
                    total_input_e = total_input_i = 0
                    for e in edges_list:
                        s1e, t1e = e
                        s_idx_e = vertex_index_map.get(s1e, -2)
                        t_idx_e = vertex_index_map.get(t1e, -2)

                        s_is_exc = (s_idx_e in exc_nodes_set) or (s_idx_e in exc_inputs_set)
                        s_is_inh = (s_idx_e in inh_nodes_set) or (s_idx_e in inh_inputs_set)
                        t_is_exc = (t_idx_e in exc_nodes_set) or (t_idx_e in exc_inputs_set)
                        t_is_inh = (t_idx_e in inh_nodes_set) or (t_idx_e in inh_inputs_set)
                        s_is_input = s_idx_e >= num_nodes
                        t_is_input = t_idx_e >= num_nodes

                        if s_is_input and not t_is_input:
                            if s_idx_e in exc_inputs_set:
                                total_input_e += 1
                            elif s_idx_e in inh_inputs_set:
                                total_input_i += 1
                        elif (not s_is_input) and (not t_is_input):
                            if s_idx_e in exc_nodes_set and t_idx_e in exc_nodes_set:
                                total_ee += 1
                            elif s_idx_e in exc_nodes_set and t_idx_e in inh_nodes_set:
                                total_ei += 1
                            elif s_idx_e in inh_nodes_set and t_idx_e in exc_nodes_set:
                                total_ie += 1
                            elif s_idx_e in inh_nodes_set and t_idx_e in inh_nodes_set:
                                total_ii += 1
                        
                    plotted_ee = plotted_ei = plotted_ie = plotted_ii = 0
                    plotted_input_e = plotted_input_i = 0
                    if edges_list:
                        sub = max(1, len(edges_list) // max_edges_plot)
                        for i, e in enumerate(edges_list):
                            if i % sub != 0:
                                continue
                            s1, t1 = e
                            si = vertex_index_map.get(s1, -1)
                            ti = vertex_index_map.get(t1, -1)
                            s_is_exc = (si in exc_nodes_set) or (si in exc_inputs_set)
                            s_is_inh = (si in inh_nodes_set) or (si in inh_inputs_set)
                            t_is_exc = (ti in exc_nodes_set) or (ti in exc_inputs_set)
                            t_is_inh = (ti in inh_nodes_set) or (ti in inh_inputs_set)
                            s_is_input = si >= num_nodes
                            t_is_input = ti >= num_nodes

                            x_c = [pos[s1][0], pos[t1][0]]; y_c = [pos[s1][1], pos[t1][1]]
                            if s_is_input and not t_is_input:
                                if si in exc_inputs_set:
                                    ax.annotate("", xy=(pos[t1][0], pos[t1][1]), xytext=(pos[s1][0], pos[s1][1]),
                                                                                arrowprops=dict(arrowstyle="->", color="gold", alpha=0.7, lw=1.0, shrinkA=6, shrinkB=6,zorder=5,))
                                    plotted_input_e += 1
                                elif si in inh_inputs_set:
                                    ax.annotate("", xy=(pos[t1][0], pos[t1][1]), xytext=(pos[s1][0], pos[s1][1]),
                                                                                arrowprops=dict(arrowstyle='->',color='grey',alpha=0.7, linewidth=1.0, shrinkA=6, shrinkB=6, zorder=5,))
                                    plotted_input_i += 1
                            elif (not s_is_input) and (not t_is_input):
                                if (si in exc_nodes_set) and (ti in exc_nodes_set):
                                    ax.plot(x_c, y_c, color=state_to_rgba(exc_I), alpha=0.92, lw=1.5, ls="-")
                                    plotted_ee += 1
                                elif (si in exc_nodes_set) and (ti in inh_nodes_set):
                                    ax.plot(x_c, y_c, color=state_to_rgba(inh_I), alpha=0.92, lw=1.5, ls="--")
                                    plotted_ii += 1
                                elif (si in inh_nodes_set) and (ti in exc_nodes_set):
                                    ax.plot(x_c, y_c, color=state_to_rgba(exc_I), alpha=0.8, lw=1.2, ls=":")
                                    plotted_ei += 1
                                elif (si in inh_nodes_set) and (ti in inh_nodes_set):
                                    ax.plot(x_c, y_c, color=state_to_rgba(inh_I), alpha=0.8, lw=1.2, ls="-.")
                                    plotted_ie += 1
                    if show_plotted_counts:
                        title_counts = (
                            f"plotted: ee={plotted_ee} | ii={plotted_ii} | ei={plotted_ei} | ie={plotted_ie} | input_e={plotted_input_e} | input_i={plotted_input_i}"
                        )
                    else:
                        title_counts = (
                            f"total: ee={total_ee} | ii={total_ii} | ei={total_ei} | ie={total_ie} | input_e={total_input_e} | input_i={total_input_i}"
                        )            
                    ax.set_title(f'{network_name} Dynamic S->I->R->S epidemic model: Frame {count}\n'
                                f'exc_S={exc_inactive} | exc_I={exc_active} | exc_R={exc_refr} | inh_S={inh_inactive} | inh_I={inh_active} | inh_R={inh_refr}\n'
                                f'{title_counts}')
                    ax.set_aspect("equal")
                    if all_x_positions and all_y_positions:
                        xmn, xmx = min(all_x_positions), max(all_x_positions)
                        ymn, ymx = min(all_y_positions), max(all_y_positions)
                        xr, yr = xmx - xmn, ymx - ymn
                        pad = 0.1
                        ax.set_xlim(xmn - xr*pad, xmx + xr*pad)
                        ax.set_ylim(ymn - yr*pad, ymx + yr*pad)
                    ax.grid(True, alpha=0.15)
                    frame_path = network_frames_dir / f"frame_{count:04d}.png"
                    plt.savefig(frame_path, dpi=dpi, bbox_inches="tight", facecolor="white")
                    plt.close(fig)
                    logger.info(f"Saved frame {count:04d}")
                except Exception as e:
                    logger.error(f"Error saving frame {count}: {e}")
                    import traceback
                    traceback.print_exc()

            count += 1
            if count >= max_frames:
                return False
            return True

        logger.info("Starting animation loop...")
        while update_state():
            pass
        logger.info("Animation finished")

        if offscreen and make_video:
            video_path = out_dir / f"{network_name}_sirs_dyn_ani.mp4"
            try:
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-framerate", str(fps),
                    "-pattern_type", "glob",
                    "-i", str(network_frames_dir / "frame_*.png"),
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    str(video_path),
                ]
                subprocess.run(cmd, check=True, capture_output=True)
                logger.info(f"Video saved to: {video_path}")
            except (subprocess.CalledProcessError, FileNotFoundError) as e:
                logger.warning(f"Could not create video with ffmpeg: {e}")

        if offscreen and make_gif:
            gif_path = out_dir / f"{network_name}_sirs_dyn_ani.gif"
            cmd_g = [
                "convert",
                "-delay",
                str(int(100.0 / max(1, fps))),
                "-loop",
                "0",
                str(network_frames_dir / "frame_*.png"),
                "-scale",
                "800x800",
                "-coalesce",
                "-fuzz",
                "5%",
                "-layers",
                "Optimize",
                str(gif_path),
            ]
            try:
                # import subprocess
                subprocess.run(cmd_g, check=True)
                print(f"Created {str(gif_path)}")
            except Exception as e:
                print(f"convert failed: {e}")

    except Exception as e:
        logger.error(f"Error processing {network_name}: {e}")
        import traceback
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(description="Animate SIRS dynamics on graph-tool networks.")
    parser.add_argument("--params-root", type=Path, default=Path(__file__).resolve().parent.parent / "gt" / "params")
    parser.add_argument("--data-dir", type=Path, help="Override data directory (defaults to params-root)")
    parser.add_argument("--out-dir", type=Path, default=Path("./frames"))
    parser.add_argument("--networks", nargs="*", help="Network names to process (omit to process all)")
    parser.add_argument("--no-offscreen", action="store_true", help="Render without saving frames")
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    parser.add_argument("--save-every", type=int, default=DEFAULT_SAVE_EVERY)
    parser.add_argument("--rewire-every", type=int, default=DEFAULT_REWIRE_EVERY)
    parser.add_argument("--rewire-count", type=int, default=DEFAULT_REWIRE_COUNT)
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--max-edges-plot", type=int, default=DEFAULT_MAX_EDGES_PLOT)
    parser.add_argument("--K", type=float, default=DEFAULT_K)
    parser.add_argument("--step", type=float, default=DEFAULT_STEP)
    parser.add_argument("--C", type=float, default=DEFAULT_C)
    parser.add_argument("--cooling", type=float, default=DEFAULT_COOLING)
    parser.add_argument("--R-layout", type=int, default=DEFAULT_R_LAYOUT)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--x", type=float, default=DEFAULT_X, help="S->I probability")
    parser.add_argument("--r-prob", type=float, default=DEFAULT_R, help="I->R probability")
    parser.add_argument("--s-prob", type=float, default=DEFAULT_S, help="R->S probability")
    parser.add_argument("--show-plotted-counts", action="store_true", help="Show plotted (subsampled) edge counts instead of total counts.",)
    parser.add_argument("--make-video", action="store_true", help="Create MP4 with ffmpeg after frames")
    parser.add_argument(
                "--make-gif",
                action=argparse.BooleanOptionalAction,
                default=True,
                help="Create GIF via ImageMagick after frames (default; use --no-make-gif to skip)",
            )
    args = parser.parse_args()

    params_root = args.params_root.expanduser().resolve()
    data_dir = args.data_dir.expanduser().resolve() if args.data_dir else params_root
    out_dir = args.out_dir.expanduser().resolve()

    params_files = sorted(data_dir.rglob("*_gt_params.json"))
    if not params_files:
        logger.error(f"No network parameter files found under {data_dir}")
        return

    selected = set(args.networks) if args.networks else None
    for params_file in params_files:
        network_name = params_file.name.removesuffix("_gt_params.json")
        if selected and network_name not in selected:
            continue
        run_network(
            network_name=network_name,
            data_dir=params_file.parent,
            out_dir=out_dir,
            no_offscreen=args.no_offscreen,
            max_frames=args.max_frames,
            save_every=args.save_every,
            rewire_every=args.rewire_every,
            rewire_count=args.rewire_count,
            dpi=args.dpi,
            fps=args.fps,
            max_edges_plot=args.max_edges_plot,
            step=args.step,
            K=args.K,
            C=args.C,
            cooling_step=args.cooling,
            R_layout=args.R_layout,
            gamma=args.gamma,
            x=args.x,
            r_prob=args.r_prob,
            s_prob=args.s_prob,
            show_plotted_counts=args.show_plotted_counts,
            make_video=args.make_video,
            make_gif=args.make_gif,
        )


if __name__ == "__main__":
    main()