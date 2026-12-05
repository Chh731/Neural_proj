#!/usr/bin/env python3

"""
Network animation using graph-tool and matplotlib.
This script creates an animated visualization of neural networks with dynamic layout.
Usage:
python dynamic_ani_general.py \
  --networks netA netB netC \
  --out-dir ./outputs \
  --max-frames 400 \
  --save-every 5 \
  --fps 15 \
  --make-video
python dynamic_ani_general.py \
  --networks my_network \
  --rewire-every 1 \
  --rewire-count 2000 \
  --save-every 2
"""
import os
import argparse
import json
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
DEFAULT_STEP = 0.005
DEFAULT_K = 0.1
DEFAULT_C = 0.3
DEFAULT_COOLING = 0.99
DEFAULT_MULTILEVEL = True
DEFAULT_R_LAYOUT = 8
DEFAULT_GAMMA = 1.0

# Animation defaults
DEFAULT_MAX_FRAMES = 300
DEFAULT_SAVE_EVERY = 10
DEFAULT_REWIRE_EVERY = 2
DEFAULT_REWIRE_COUNT = 1000
DEFAULT_DPI = 200
DEFAULT_FPS = 10
DEFAULT_MAX_EDGES_PLOT = 5_000_000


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
    show_plotted_counts: bool = False,
    make_video: bool = False,
    make_gif: bool = True,
):
    logger.info(f"Loading network: {network_name}")
    try:
        from network_builder import build_network
        from network_utils import draw_gradient_edge

        network = build_network(network_name, str(data_dir))
        g = network.graph

        num_nodes = network.num_nodes
        num_input_nodes = network.num_input_nodes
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

        # Edge list for rewiring
        edges = list(g.edges())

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
            nonlocal count, all_x_positions, all_y_positions, edges
            count += 1

            # Update layout
            sfdp_layout(g, pos=pos, K=K, init_step=step, max_iter=1)

            # Rewire edges
            if edges and count % rewire_every == 0 and rewire_count > 0:
                edge_indices = [
                    randint(0, len(edges) - 1)
                    for _ in range(min(rewire_count, len(edges)))
                ]
                for ei in edge_indices:
                    if ei >= len(edges):
                        continue
                    e = edges[ei]
                    try:
                        s1, t1 = e
                        t2 = g.vertex(randint(0, g.num_vertices() - 1))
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

            # Save frame
            if offscreen and (count % save_every == 0 or count == max_frames):
                try:
                    fig, ax = plt.subplots(1, 1, figsize=(12, 12), dpi=dpi)

                    x_pos_list = [pos[v][0] for v in g.vertices()]
                    y_pos_list = [pos[v][1] for v in g.vertices()]
                    all_x_positions.extend(x_pos_list)
                    all_y_positions.extend(y_pos_list)

                    exc_x, exc_y, exc_s = [], [], []
                    inh_x, inh_y, inh_s = [], [], []

                    for v in g.vertices():
                        v_idx = vertex_index_map[v]
                        deg = v.out_degree() + v.in_degree()
                        is_ex = (v_idx in exc_nodes_set) or (v_idx in exc_inputs_set)
                        is_inh = (v_idx in inh_nodes_set) or (v_idx in inh_inputs_set)
                        if is_ex:
                            exc_x.append(pos[v][0])
                            exc_y.append(pos[v][1])
                            exc_s.append(25 + deg * 2.5)
                        elif is_inh:
                            inh_x.append(pos[v][0])
                            inh_y.append(pos[v][1])
                            inh_s.append(15 + deg * 1.5)

                    if len(exc_x) > 0:
                        ax.scatter(exc_x, exc_y, c="red", label="Excitatory", s=exc_s, alpha=0.15, edgecolors="white", linewidth=1, )
                    if len(inh_x) > 0:
                        ax.scatter(inh_x, inh_y, c="green", label="Inhibitory", s=inh_s, alpha=0.15, edgecolors="white", linewidth=1, )

                    ax.set_facecolor("white")
                    ax.legend(loc="upper right", framealpha=0.8)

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

                    # Plot edges (subsampled)
                    plotted_ee = plotted_ei = plotted_ie = plotted_ii = 0
                    plotted_input_e = plotted_input_i = 0
                    if edges_list:
                        sub = max(1, len(edges_list) // max_edges_plot)
                        for i, e in enumerate(edges_list):
                            if i % sub != 0:
                                continue
                            s1p, t1p = e
                            s_idx_p = vertex_index_map.get(s1p, -1)
                            t_idx_p = vertex_index_map.get(t1p, -1)
                            x_c = [pos[s1p][0], pos[t1p][0]]
                            y_c = [pos[s1p][1], pos[t1p][1]]

                            if s_idx_p in exc_nodes_set and t_idx_p in exc_nodes_set:
                                ax.plot(x_c, y_c, "red", alpha=0.9, lw=1.2, ls="-")
                                plotted_ee += 1
                            elif s_idx_p in inh_nodes_set and t_idx_p in inh_nodes_set:
                                ax.plot(x_c, y_c, "green", alpha=0.9, lw=1.2, ls="--")
                                plotted_ii += 1
                            elif s_idx_p in exc_nodes_set and t_idx_p in inh_nodes_set:
                                draw_gradient_edge(
                                    ax,
                                    (pos[s1p][0], pos[s1p][1]),
                                    (pos[t1p][0], pos[t1p][1]),
                                    c0="red",
                                    c1="green",
                                    alpha=0.8,
                                    linewidth=1.0,
                                    linestyle=":",
                                )
                                plotted_ei += 1
                            elif s_idx_p in inh_nodes_set and t_idx_p in exc_nodes_set:
                                draw_gradient_edge(
                                    ax,
                                    (pos[s1p][0], pos[s1p][1]),
                                    (pos[t1p][0], pos[t1p][1]),
                                    c0="green",
                                    c1="red",
                                    alpha=0.8,
                                    linewidth=1.0,
                                    linestyle="-.",
                                )
                                plotted_ie += 1
                            elif s_idx_p in exc_inputs_set:
                                ax.annotate(
                                    "",
                                    xy=(pos[t1p][0], pos[t1p][1]),
                                    xytext=(pos[s1p][0], pos[s1p][1]),
                                    arrowprops=dict(
                                        arrowstyle="->",
                                        color="gold",
                                        alpha=0.7,
                                        lw=0.9,
                                        shrinkA=6,
                                        shrinkB=6,
                                        zorder=5,
                                    ),
                                )
                                plotted_input_e += 1
                            elif s_idx_p in inh_inputs_set:
                                ax.annotate(
                                    "",
                                    xy=(pos[t1p][0], pos[t1p][1]),
                                    xytext=(pos[s1p][0], pos[s1p][1]),
                                    arrowprops=dict(
                                        arrowstyle="->",
                                        color="grey",
                                        alpha=0.7,
                                        lw=0.9,
                                        shrinkA=6,
                                        shrinkB=6,
                                        zorder=5,
                                    ),
                                )
                                plotted_input_i += 1

                    if show_plotted_counts:
                        title_counts = (
                            f"plotted: ee={plotted_ee} ii={plotted_ii} ei={plotted_ei} ie={plotted_ie} | "
                            f"input_e={plotted_input_e} input_i={plotted_input_i}"
                        )
                    else:
                        title_counts = (
                            f"total: ee={total_ee} ii={total_ii} ei={total_ei} ie={total_ie} | "
                            f"input_e={total_input_e} input_i={total_input_i}"
                        )

                    ax.set_title(
                        f"{network_name} | Frame {count} | {title_counts}",
                        fontsize=10,
                    )
                    ax.set_aspect("equal")

                    if all_x_positions and all_y_positions:
                        xmn, xmx = min(all_x_positions), max(all_x_positions)
                        ymn, ymx = min(all_y_positions), max(all_y_positions)
                        xr, yr = xmx - xmn, ymx - ymn
                        pad = 0.1
                        ax.set_xlim(xmn - xr * pad, xmx + xr * pad)
                        ax.set_ylim(ymn - yr * pad, ymx + yr * pad)
                    ax.grid(True, alpha=0.15)

                    frame_path = network_frames_dir / f"frame_{count:04d}.png"
                    plt.savefig(
                        frame_path,
                        dpi=dpi,
                        bbox_inches="tight",
                        facecolor="white",
                    )
                    plt.close(fig)
                    logger.info(f"Saved frame {count:04d}")
                except Exception as e:
                    logger.error(f"Error saving frame {count}: {e}")
                    import traceback

                    traceback.print_exc()

            if count >= max_frames:
                return False
            return True

        logger.info("Starting animation loop...")
        while update_state():
            pass
        logger.info("Animation finished")

        if offscreen and make_video:
            video_path = out_dir / f"{network_name}_dynamic.mp4"
            try:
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
                subprocess.run(cmd, check=True, capture_output=True)
                logger.info(f"Video saved to: {video_path}")
            except (subprocess.CalledProcessError, FileNotFoundError) as e:
                logger.warning(f"Could not create video with ffmpeg: {e}")

        if offscreen and make_gif:
            gif_path = out_dir / f"{network_name}_dynamic.gif"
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

    parser = argparse.ArgumentParser(
        description="Animate dynamic layout for graph-tool networks."
    )
    parser.add_argument(
        "--params-root",
        type=Path,
        default=default_params_root,
        help="Directory containing *_gt_params.json files.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Override data directory (defaults to params-root).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("./frames"),
        help="Output directory for frames/videos.",
    )
    parser.add_argument(
        "--networks",
        nargs="*",
        help="Network names to process (omit to process all).",
    )
    parser.add_argument(
        "--no-offscreen",
        action="store_true",
        help="Render without saving frames.",
    )
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    parser.add_argument("--save-every", type=int, default=DEFAULT_SAVE_EVERY)
    parser.add_argument("--rewire-every", type=int, default=DEFAULT_REWIRE_EVERY)
    parser.add_argument("--rewire-count", type=int, default=DEFAULT_REWIRE_COUNT)
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--max-edges-plot", type=int, default=DEFAULT_MAX_EDGES_PLOT)
    parser.add_argument("--step", type=float, default=DEFAULT_STEP)
    parser.add_argument("--K", type=float, default=DEFAULT_K)
    parser.add_argument("--C", type=float, default=DEFAULT_C)
    parser.add_argument("--cooling", type=float, default=DEFAULT_COOLING)
    parser.add_argument("--R-layout", type=int, default=DEFAULT_R_LAYOUT)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--show-plotted-counts", action="store_true", help="Show plotted (subsampled) edge counts instead of total counts.",)
    parser.add_argument("--make-video", action="store_true", help="Create MP4 with ffmpeg after saving frames.")
    parser.add_argument("--make-gif", action=argparse.BooleanOptionalAction, default=True, help="Create GIF via ImageMagick after frames (default; use --no-make-gif to skip)",)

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
            multilevel=True,
            R_layout=args.R_layout,
            gamma=args.gamma,
            show_plotted_counts=args.show_plotted_counts,
            make_video=args.make_video,
            make_gif=args.make_gif,
        )


if __name__ == "__main__":
    main()