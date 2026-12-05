#!/usr/bin/env python3

"""
SIRS epidemic model animation using graph-tool and matplotlib.
This script creates an animated visualization of S->I->R->S dynamics on neural networks.
Usage:
python sirs_ani_general.py \
  --networks my_network \
  --x 0.008 --r-prob 0.3 --s-prob 0.02 \
  --max-frames 500 --save-every 5 --fps 15 \
  --make-video \
  --out-dir ./sirs_outputs
python sirs_ani_general.py \
  --data-dir /path/to/gt/params \
  --networks net1 net2 net3 \
  --save-every 10
"""
import os
import argparse
import subprocess
import sys
from pathlib import Path
from random import randint, shuffle, random

os.environ["OMP_WAIT_POLICY"] = "active"
os.environ["OMP_NUM_THREADS"] = "16"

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

# Layout defaults
DEFAULT_STEP = 0.02
DEFAULT_K = 2.0
DEFAULT_C = 100.0
DEFAULT_COOLING = 0.99
DEFAULT_MULTILEVEL = True
DEFAULT_R_LAYOUT = 20
DEFAULT_GAMMA = 1.0

# SIRS model defaults
DEFAULT_X = 0.004  # spontaneous outbreak probability (S -> I)
DEFAULT_R = 0.4    # recovery probability (I -> R)
DEFAULT_S = 0.04   # loss of immunity probability (R -> S)

# Animation defaults
DEFAULT_MAX_FRAMES = 300
DEFAULT_SAVE_EVERY = 5
DEFAULT_DPI = 250
DEFAULT_FPS = 10
DEFAULT_MAX_EDGES_PLOT = 5_000_000

from network_utils import state_to_rgba, draw_gradient_edge

def run_network(
    network_name: str,
    data_dir: Path,
    out_dir: Path,
    no_offscreen: bool = False,
    max_frames: int = DEFAULT_MAX_FRAMES,
    save_every: int = DEFAULT_SAVE_EVERY,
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
    x_prob: float = DEFAULT_X,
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

        offscreen = True
        network_frames_dir = out_dir / network_name
        if offscreen:
            network_frames_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Frames will be saved to: {network_frames_dir}")

        count = 0
        frame_limits = None
        all_x_positions = []
        all_y_positions = []
        vertex_index_map = {v: i for i, v in enumerate(g.vertices())}

        def update_state():
            nonlocal count, frame_limits, all_x_positions, all_y_positions
            exc_refractory.a = False
            inh_refractory.a = False

            exc_active = exc_inactive = exc_refr = 0
            inh_active = inh_inactive = inh_refr = 0

            for v in g.vertices():
                v_idx = vertex_index_map[v]
                v_idx = vertex_index_map[v]
                is_exc = (v_idx in exc_nodes_set) or (v_idx in exc_inputs_set)
                is_inh = (v_idx in inh_nodes_set) or (v_idx in inh_inputs_set)
                if is_exc:
                    st = curr_exc_state[v]
                    if np.allclose(st, exc_I):
                        exc_active += 1
                    elif np.allclose(st, exc_R):
                        exc_refr += 1
                    else:
                        exc_inactive += 1
                if is_inh:
                    st = curr_inh_state[v]
                    if np.allclose(st, inh_I):
                        inh_active += 1
                    elif np.allclose(st, inh_R):
                        inh_refr += 1
                    else:
                        inh_inactive += 1

            if count == 0 and exc_active == 0 and inh_active == 0:
                vs_list = list(g.vertices())
                shuffle(vs_list)
                for v in vs_list[:40]:
                    v_idx = vertex_index_map[v]
                    if (v_idx in exc_nodes_set) or (v_idx in exc_inputs_set):
                        curr_exc_state[v] = exc_I
                        break
                for v in vs_list[40:80]:
                    v_idx = vertex_index_map[v]
                    if (v_idx in inh_nodes_set) or (v_idx in inh_inputs_set):
                        curr_inh_state[v] = inh_I
                        break
                        
                
            vs_list = list(g.vertices())
            shuffle(vs_list)
            for v in vs_list:
                v_idx = vertex_index_map[v]
                is_exc = (v_idx in excitation_nodes) or (v_idx in excitatory_inputs)
                is_inh = (v_idx in inhibitory_nodes) or (v_idx in inhibitory_inputs)

                if is_exc:
                    st = curr_exc_state[v]
                    if np.allclose(st, exc_I):
                        if random() < r_prob:
                            curr_exc_state[v] = exc_R
                    elif np.allclose(st, exc_S):
                        if random() < x_prob:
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
                        if random() < x_prob:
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

            if offscreen and (count % save_every == 0 or count == max_frames - 1):
                try:
                    fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=dpi)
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
                                        
                    exc_i_x, exc_i_y, exc_i_s, exc_i_c = [], [], [], []
                    exc_s_x, exc_s_y, exc_s_s, exc_s_c = [], [], [], []
                    exc_r_x, exc_r_y, exc_r_s, exc_r_c = [], [], [], []
                    inh_i_x, inh_i_y, inh_i_s, inh_i_c = [], [], [], []
                    inh_s_x, inh_s_y, inh_s_s, inh_s_c = [], [], [], []
                    inh_r_x, inh_r_y, inh_r_s, inh_r_c = [], [], [], []

                    for v in g.vertices():
                        v_idx = vertex_index_map[v]
                        deg = v.out_degree() + v.in_degree()
                        is_exc = (v_idx in exc_nodes_set) or (v_idx in exc_inputs_set)
                        is_inh = (v_idx in inh_nodes_set) or (v_idx in inh_inputs_set)
                        if is_exc:
                            st = curr_exc_state[v]
                            if np.allclose(st, exc_I):
                                exc_i_x.append(pos[v][0]); exc_i_y.append(pos[v][1])
                                exc_i_s.append(25 + deg * 2.5); exc_i_c.append(state_to_rgba(st))
                            elif np.allclose(st, exc_R):
                                exc_r_x.append(pos[v][0]); exc_r_y.append(pos[v][1])
                                exc_r_s.append(15 + deg * 1.5); exc_r_c.append(state_to_rgba(st))
                            elif np.allclose(st, exc_S):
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
                            elif np.allclose(st, inh_S):
                                inh_s_x.append(pos[v][0]); inh_s_y.append(pos[v][1])
                                inh_s_s.append(5 + deg * 0.5); inh_s_c.append(state_to_rgba(st))

                    if exc_i_x: ax.scatter(exc_i_x, exc_i_y, c=exc_i_c, s=exc_i_s, alpha=0.9, edgecolors="white", lw=0.5, label='Active Excitatory (I)', zorder=3)
                    if exc_r_x: ax.scatter(exc_r_x, exc_r_y, c=exc_r_c, s=exc_r_s, alpha=0.7, edgecolors="white", lw=0.5, label='Refractory Excitatory (R)', zorder=2)
                    if exc_s_x: ax.scatter(exc_s_x, exc_s_y, c=exc_s_c, s=exc_s_s, alpha=0.5, edgecolors="white", lw=0.5, label='Inactive Excitatory (S)', zorder=1)
                    if inh_i_x: ax.scatter(inh_i_x, inh_i_y, c=inh_i_c, s=inh_i_s, alpha=0.9, edgecolors="white", lw=0.5, label='Active Inhibitory (I)', zorder=3)
                    if inh_r_x: ax.scatter(inh_r_x, inh_r_y, c=inh_r_c, s=inh_r_s, alpha=0.7, edgecolors="white", lw=0.5, label='Refractory Inhibitory (R)', zorder=2)
                    if inh_s_x: ax.scatter(inh_s_x, inh_s_y, c=inh_s_c, s=inh_s_s, alpha=0.5, edgecolors="white", lw=0.5, label='Inactive Inhibitory (S)', zorder=1)

                    ax.set_facecolor("white")
                    ax.legend(loc="upper right", fontsize=7, framealpha=0.8) #, ncol=3)

                    edges_list = list(g.edges())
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
                    def _draw_edge_trajectory(
                        p_s, p_t,
                        s_st, t_st,
                        c_I, c_R, c_S,
                    ):
                        # Match gt_SIR_ani.py transmission effect (I > R > S, gradient edge with "-.")
                        if np.allclose(s_st, c_I) or np.allclose(t_st, c_I):
                            draw_gradient_edge(
                                ax, p_s, p_t,
                                c0=state_to_rgba(s_st), c1=state_to_rgba(t_st),
                                alpha=0.8, linewidth=1.2, linestyle="-.",
                            )
                        elif np.allclose(s_st, c_R) or np.allclose(t_st, c_R):
                            draw_gradient_edge(
                                ax, p_s, p_t,
                                c0=state_to_rgba(s_st), c1=state_to_rgba(t_st),
                                alpha=0.8, linewidth=1.2, linestyle="-.",
                            )
                        elif np.allclose(s_st, c_S) or np.allclose(t_st, c_S):
                            draw_gradient_edge(
                                ax, p_s, p_t,
                                c0=state_to_rgba(s_st), c1=state_to_rgba(t_st),
                                alpha=0.8, linewidth=1.2, linestyle="-.",
                            )

                    if edges_list:
                        sub = max(1, len(edges_list) // max_edges_plot)
                        for i, e in enumerate(edges_list):
                            if i % sub != 0:
                                continue
                            s1p, t1p = e
                            s_idx_p = vertex_index_map.get(s1p, -1)
                            t_idx_p = vertex_index_map.get(t1p, -1)

                            s_is_exc = (s_idx_p in exc_nodes_set) or (s_idx_p in exc_inputs_set)
                            t_is_exc = (t_idx_p in exc_nodes_set) or (t_idx_p in exc_inputs_set)
                            s_is_inh = (s_idx_p in inh_nodes_set) or (s_idx_p in inh_inputs_set)
                            t_is_inh = (t_idx_p in inh_nodes_set) or (t_idx_p in inh_inputs_set)

                            p_s = (pos[s1p][0], pos[s1p][1])
                            p_t = (pos[t1p][0], pos[t1p][1])

                            s_st_e = curr_exc_state[s1p]
                            t_st_e = curr_exc_state[t1p]
                            s_st_i = curr_inh_state[s1p]
                            t_st_i = curr_inh_state[t1p]

                            if s_is_exc and t_is_exc:
                                _draw_edge_trajectory(p_s, p_t, s_st_e, t_st_e, exc_I, exc_R, exc_S)
                                plotted_ee += 1
                            elif s_is_inh and t_is_inh:
                                _draw_edge_trajectory(p_s, p_t, s_st_i, t_st_i, inh_I, inh_R, inh_S)
                                plotted_ii += 1
                            elif s_is_inh and t_is_exc:
                                if (
                                    np.allclose(s_st_i, inh_I) or np.allclose(t_st_e, exc_I)
                                    or np.allclose(s_st_i, inh_R) or np.allclose(t_st_e, exc_R)
                                    or np.allclose(s_st_i, inh_S) or np.allclose(t_st_e, exc_S)
                                ):
                                    draw_gradient_edge(
                                        ax, p_s, p_t,
                                        c0=state_to_rgba(s_st_i), c1=state_to_rgba(t_st_e),
                                        alpha=0.8, linewidth=1.2, linestyle="-.",
                                    )
                                plotted_ie += 1
                            elif s_is_exc and t_is_inh:
                                if (
                                    np.allclose(s_st_e, exc_I) or np.allclose(t_st_i, inh_I)
                                    or np.allclose(s_st_e, exc_R) or np.allclose(t_st_i, inh_R)
                                    or np.allclose(s_st_e, exc_S) or np.allclose(t_st_i, inh_S)
                                ):
                                    draw_gradient_edge(
                                        ax, p_s, p_t,
                                        c0=state_to_rgba(s_st_e), c1=state_to_rgba(t_st_i),
                                        alpha=0.8, linewidth=1.2, linestyle="-.",
                                    )
                                plotted_ei += 1

                    if show_plotted_counts:
                        title_counts = (
                            f"plotted: ee={plotted_ee} | ii={plotted_ii} | ei={plotted_ei} | ie={plotted_ie}"
                        )
                    else:
                        title_counts = (
                            f"total: ee={total_ee} | ii={total_ii} | ei={total_ei} | ie={total_ie} | input_e={total_input_e} | input_i={total_input_i}"
                        ) 
                    ax.set_title(f'{network_name} S->I->R->S epidemic model: Frame {count}\n'
                                f' exc_I={exc_active} | exc_S={exc_inactive} | exc_R={exc_refr} | inh_I={inh_active} | inh_S={inh_inactive} | inh_R={inh_refr}\n'
                                f'{title_counts}')
                        
                    ax.set_aspect("equal")

                    if all_x_positions and all_y_positions:
                        xmn, xmx = min(all_x_positions), max(all_x_positions)
                        ymn, ymx = min(all_y_positions), max(all_y_positions)
                        xr, yr = xmx - xmn, ymx - ymn
                        pad = 0.1
                        frame_limits = (xmn - xr * pad, xmx + xr * pad, ymn - yr * pad, ymx + yr * pad)

                    if frame_limits:
                        ax.set_xlim(frame_limits[0], frame_limits[1])
                        ax.set_ylim(frame_limits[2], frame_limits[3])

                    ax.grid(True, alpha=0.15)
                    frame_path = network_frames_dir / f"frame_{count:04d}.png"
                    plt.savefig(frame_path, dpi=dpi, bbox_inches="tight", facecolor="white")
                    plt.close(fig)
                    logger.info(f"Saved frame {count:04d}")
                except Exception as e:
                    logger.error(f"Error saving frame {count}: {e}")
                    import traceback

                    traceback.print_exc()
                finally:
                    newly_exc_transmited.a = False
                    newly_inh_transmited.a = False
                    newly_exc_to_S.a = False
                    newly_inh_to_S.a = False
                    exc_si_edges.clear()
                    inh_si_edges.clear()
            count += 1
            if count >= max_frames:
                return False
            return True

        logger.info("Starting animation loop...")
        while update_state():
            pass
        logger.info("Animation finished")

        if offscreen and make_video:
            video_path = out_dir / f"{network_name}_sirs.mp4"
            cmd = [
                "ffmpeg",
                "-y",
                "-framerate",
                str(fps),
                "-pattern_type",
                "glob",
                "-i",
                str(network_frames_dir / "frame_*.png"),
                "-vf",
                "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(video_path),
            ]
            try:
                # import subprocess
                subprocess.run(cmd, check=True, capture_output=True)
                logger.info(f"Video saved to: {video_path}")
            except Exception as e:
                print(f"ffmpeg failed: {e}")

        if offscreen and make_gif:
            gif_path = out_dir / f"{network_name}_sirs_ani.gif"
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
    script_dir = Path(__file__).resolve().parent
    default_params_root = script_dir.parent / "gt" / "params"

    parser = argparse.ArgumentParser(description="Animate SIRS model on graph-tool networks.")
    parser.add_argument("--params-root", type=Path, default=default_params_root)
    parser.add_argument("--data-dir", type=Path, help="Override data directory")
    parser.add_argument("--out-dir", type=Path, default=Path("./frames"))
    parser.add_argument("--networks", nargs="*", help="Network names to process")
    parser.add_argument("--no-offscreen", action="store_true")
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    parser.add_argument("--save-every", type=int, default=DEFAULT_SAVE_EVERY)
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--max-edges-plot", type=int, default=DEFAULT_MAX_EDGES_PLOT)
    parser.add_argument("--step", type=float, default=DEFAULT_STEP)
    parser.add_argument("--K", type=float, default=DEFAULT_K)
    parser.add_argument("--C", type=float, default=DEFAULT_C)
    parser.add_argument("--cooling", type=float, default=DEFAULT_COOLING)
    parser.add_argument("--R-layout", type=int, default=DEFAULT_R_LAYOUT)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--x", type=float, default=DEFAULT_X, help="S->I probability")
    parser.add_argument("--r-prob", type=float, default=DEFAULT_R, help="I->R probability")
    parser.add_argument("--s-prob", type=float, default=DEFAULT_S, help="R->S probability")
    parser.add_argument("--show-plotted-counts", action="store_true")
    parser.add_argument("--make-video", action="store_true")
    parser.add_argument(
            "--make-gif",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Create GIF via ImageMagick after frames (default; use --no-make-gif to skip)",
        )

    args = parser.parse_args()

    data_dir = args.data_dir.expanduser().resolve() if args.data_dir else args.params_root.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()

    params_files = sorted(data_dir.rglob("*_gt_params.json"))
    if not params_files:
        logger.error(f"No *_gt_params.json found under {data_dir}")
        return

    selected = set(args.networks) if args.networks else None
    for pf in params_files:
        name = pf.name.removesuffix("_gt_params.json")
        if selected and name not in selected:
            continue
        run_network(
            network_name=name,
            data_dir=pf.parent,
            out_dir=out_dir,
            no_offscreen=args.no_offscreen,
            max_frames=args.max_frames,
            save_every=args.save_every,
            dpi=args.dpi,
            fps=args.fps,
            max_edges_plot=args.max_edges_plot,
            step=args.step,
            K=args.K,
            C=args.C,
            cooling_step=args.cooling,
            multilevel=args.multilevel if "multilevel" in locals() else True,
            R_layout=args.R_layout,
            gamma=args.gamma,
            x_prob=args.x,
            r_prob=args.r_prob,
            s_prob=args.s_prob,
            show_plotted_counts=args.show_plotted_counts,
            make_video=args.make_video,
            make_gif=args.make_gif,
        )


if __name__ == "__main__":
    main()