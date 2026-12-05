# network_utils.py
import os
import json
import csv
from typing import List, Dict, Any, Tuple
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

def load_network_data(
    network_name: str, data_dir: str
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    int,
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    int,
]:
    """Load network data exactly as in the original script.

    Args:
        network_name: Name of the network to load.
        data_dir: Directory containing the network CSV and JSON files.

    Returns:
        A tuple containing:
            - nodes_data: List of dictionaries for regular nodes.
            - edges_data: List of dictionaries for regular edges.
            - num_nodes: Number of regular populations/nodes.
            - input_nodes_data: List of dictionaries for input nodes.
            - input_edges_data: List of dictionaries for input edges.
            - num_input_nodes: Number of input vertices.
    """
    nodes_file = os.path.join(data_dir, f"{network_name}_nodes.csv")
    nodes_data: List[Dict[str, Any]] = []
    with open(nodes_file, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            nodes_data.append(row)

    input_nodes_file = os.path.join(data_dir, f"{network_name}_input_nodes.csv")
    input_nodes_data: List[Dict[str, Any]] = []
    if os.path.exists(input_nodes_file):
        with open(input_nodes_file, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                input_nodes_data.append(row)

    edges_file = os.path.join(data_dir, f"{network_name}_edges.csv")
    edges_data: List[Dict[str, Any]] = []
    with open(edges_file, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            edges_data.append(row)

    input_edges_file = os.path.join(data_dir, f"{network_name}_input_edges.csv")
    input_edges_data: List[Dict[str, Any]] = []
    if os.path.exists(input_edges_file):
        with open(input_edges_file, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                input_edges_data.append(row)

    params_file = os.path.join(data_dir, f"{network_name}_gt_params.json")
    with open(params_file, "r") as f:
        params_data: Dict[str, Any] = json.load(f)
        num_nodes = params_data["number_of_populations"]
        num_input_nodes = params_data.get(
            "number_input_vertices", len(input_nodes_data)
        )

    return (
        nodes_data,
        edges_data,
        num_nodes,
        input_nodes_data,
        input_edges_data,
        num_input_nodes,
    )


def interpolate_color(color1, color2, factor):
    """Interpolate between two colors.

    Args:
        color1: A list/tuple in RGBA format [r, g, b, a].
        color2: A list/tuple in RGBA format [r, g, b, a].
        factor: Interpolation factor between 0 and 1.

    Returns:
        Interpolated RGBA color as a list.
    """
    return [
        color1[0] + (color2[0] - color1[0]) * factor,
        color1[1] + (color2[1] - color1[1]) * factor,
        color1[2] + (color2[2] - color1[2]) * factor,
        color1[3] + (color2[3] - color1[3]) * factor,
    ]


def state_to_rgba(state_value):
    """Convert state vector to RGBA values for smooth transitions.

    Args:
        state_value: A list representing the RGBA color of a state.

    Returns:
        The RGBA representation of the given state.
    """
    # Compare with tolerance since we're now using float values from colormaps
    def approx_equal(a, b, tol=1e-6):
        return (
            abs(a[0] - b[0]) < tol
            and abs(a[1] - b[1]) < tol
            and abs(a[2] - b[2]) < tol
            and abs(a[3] - b[3]) < tol
        )

    # Excitatory states
    if approx_equal(state_value, exc_S):  # S - inactive
        return exc_S
    elif approx_equal(state_value, exc_I):  # I - Active
        return exc_I
    elif approx_equal(state_value, exc_R):  # R - Refractory
        return exc_R
    # Inhibitory states
    elif approx_equal(state_value, inh_S):  # S - inactive
        return inh_S
    elif approx_equal(state_value, inh_I):  # I - Active
        return inh_I
    elif approx_equal(state_value, inh_R):  # R - Refractory
        return inh_R
    else:
        return state_value


def draw_gradient_edge(ax, src_pos, dst_pos, c0, c1, alpha=0.8, linewidth=1.2, linestyle='-', n=40):
    """
    Draw a straight edge with a color gradient from c0 (source) to c1 (destination).
    
    Args:
        ax: matplotlib axis
        src_pos: (x,y) of source
        dst_pos: (x,y) of destination
        c0: color at source
        c1: color at destination
        alpha: transparency
        linewidth: line width
        linestyle: line style
        n: number of segments (higher = smoother gradient)
    """
    x0, y0 = src_pos
    x1, y1 = dst_pos
    t = np.linspace(0, 1, n)
    x = x0 + t * (x1 - x0)
    y = y0 + t * (y1 - y0)
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    cmap = LinearSegmentedColormap.from_list("grad", [c0, c1])
    lc = LineCollection(segments, cmap=cmap, norm=plt.Normalize(0, 1))
    lc.set_array(t)
    lc.set_alpha(alpha)
    lc.set_linewidth(linewidth)
    lc.set_linestyle(linestyle)
    ax.add_collection(lc)

# State color definitions (shared constants)
import matplotlib.pyplot as plt

cmap_S = plt.get_cmap("tab20c")
cmap_I = plt.get_cmap("coolwarm")
cmap_R = plt.get_cmap("viridis")

# Excitatory state colors
exc_S = list(cmap_S(0.1))
exc_I = list(cmap_I(0.1))
exc_R = list(cmap_R(0.3))

# Inhibitory state colors
inh_S = list(cmap_S(0.9))
inh_I = list(cmap_I(0.9))
inh_R = list(cmap_R(0.9))