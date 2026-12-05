# network_builder.py
from dataclasses import dataclass, field
from typing import Dict, List, Set, Any

import numpy as np
from graph_tool.all import Graph, price_network
from graph_tool.dynamics import AxelrodState, PottsGlauberState


@dataclass
class NetworkBuildResult:
    """Container for the constructed network and its metadata."""

    graph: Graph
    nodes_data: List[Dict[str, Any]]
    edges_data: List[Dict[str, Any]]
    input_nodes_data: List[Dict[str, Any]]
    input_edges_data: List[Dict[str, Any]]
    num_nodes: int
    num_input_nodes: int
    node_id_to_index: Dict[str, int]
    input_id_to_index: Dict[str, int]
    excitation_nodes: Set[int] = field(default_factory=set)
    inhibitory_nodes: Set[int] = field(default_factory=set)
    excitatory_inputs: Set[int] = field(default_factory=set)
    inhibitory_inputs: Set[int] = field(default_factory=set)
    edge_counts: Dict[str, int] = field(default_factory=dict)
    input_edge_counts: Dict[str, int] = field(default_factory=dict)


def build_network_from_data(
    nodes_data: List[Dict[str, Any]],
    edges_data: List[Dict[str, Any]],
    num_nodes: int,
    input_nodes_data: List[Dict[str, Any]],
    input_edges_data: List[Dict[str, Any]],
    num_input_nodes: int,
    price_c: float = 0.8,
) -> NetworkBuildResult:
    """Build a graph-tool network from pre-loaded CSV/JSON data.

    This function constructs the Price network, maps node IDs to indices,
    classifies excitatory/inhibitory nodes and inputs, adds input edges,
    and returns counts for internal and input edge types.

    Args:
        nodes_data: List of regular node records.
        edges_data: List of regular edge records.
        num_nodes: Number of regular nodes.
        input_nodes_data: List of input node records.
        input_edges_data: List of input edge records.
        num_input_nodes: Number of input nodes.
        price_c: Clustering parameter for price_network.

    Returns:
        A NetworkBuildResult containing the graph and all mappings/counts.
    """
    total_vertices = num_nodes + num_input_nodes
    g = price_network(total_vertices, c=price_c, directed=False)

    # Placeholder initial states (preserved for compatibility)
    _ = AxelrodState(g, f=10, q=30, r=int(0.005))
    _ = PottsGlauberState(g, np.eye(4) * 0.1)

    # Build index mappings
    node_id_to_index: Dict[str, int] = {}
    for i, node_info in enumerate(nodes_data[:num_nodes]):
        node_id = node_info["node_id"]
        node_id_to_index[node_id] = i

    input_id_to_index: Dict[str, int] = {}
    for i, node_info in enumerate(input_nodes_data[:num_input_nodes]):
        component_id = node_info["component"]
        input_id_to_index[component_id] = num_nodes + i

    # Classify regular nodes
    excitation_nodes: Set[int] = set()
    inhibitory_nodes: Set[int] = set()
    for node_info in nodes_data[:num_nodes]:
        node_id = node_info["node_id"]
        node_type = node_info["type"]
        if node_id not in node_id_to_index:
            continue
        idx = node_id_to_index[node_id]
        if node_type == "Inh":
            inhibitory_nodes.add(idx)
        elif node_type == "Exc":
            excitation_nodes.add(idx)

    # Count internal edges and edge types
    edge_count = 0
    ee_count = 0
    ei_count = 0
    ie_count = 0
    ii_count = 0
    for edge_info in edges_data:
        src_id = edge_info["source"]
        tgt_id = edge_info["target"]
        src_type = edge_info["source_type"]
        tgt_type = edge_info["target_type"]
        if src_id in node_id_to_index and tgt_id in node_id_to_index:
            edge_count += 1
        if src_type == "Exc" and tgt_type == "Exc":
            ee_count += 1
        elif src_type == "Exc" and tgt_type == "Inh":
            ei_count += 1
        elif src_type == "Inh" and tgt_type == "Exc":
            ie_count += 1
        elif src_type == "Inh" and tgt_type == "Inh":
            ii_count += 1

    # Classify input nodes
    excitatory_inputs: Set[int] = set()
    inhibitory_inputs: Set[int] = set()
    for node_info in input_nodes_data[:num_input_nodes]:
        component_id = node_info["component"]
        node_type = node_info["type"]
        if component_id not in input_id_to_index:
            continue
        idx = input_id_to_index[component_id]
        if node_type == "Inh":
            inhibitory_inputs.add(idx)
        elif node_type == "Exc":
            excitatory_inputs.add(idx)

    # Add input edges to graph and count
    input_edge_count = 0
    input_ee_count = 0
    input_ii_count = 0
    for input_edge_info in input_edges_data:
        input_src_id = input_edge_info["source"]
        input_tgt_id = input_edge_info["target"]
        input_src_type = input_edge_info["source_type"]
        # input_tgt_type = input_edge_info["target_type"]  # not needed
        if input_src_id in input_id_to_index and input_tgt_id in node_id_to_index:
            input_src_idx = input_id_to_index[input_src_id]
            input_tgt_idx = node_id_to_index[input_tgt_id]
            g.add_edge(input_src_idx, input_tgt_idx)
            input_edge_count += 1
        if input_src_type == "Exc":
            input_ee_count += 1
        elif input_src_type == "Inh":
            input_ii_count += 1

    edge_counts = {
        "total_internal": edge_count,
        "EE": ee_count,
        "EI": ei_count,
        "IE": ie_count,
        "II": ii_count,
    }
    input_edge_counts = {
        "total_input": input_edge_count,
        "input_EE": input_ee_count,
        "input_II": input_ii_count,
    }

    return NetworkBuildResult(
        graph=g,
        nodes_data=nodes_data,
        edges_data=edges_data,
        input_nodes_data=input_nodes_data,
        input_edges_data=input_edges_data,
        num_nodes=num_nodes,
        num_input_nodes=num_input_nodes,
        node_id_to_index=node_id_to_index,
        input_id_to_index=input_id_to_index,
        excitation_nodes=excitation_nodes,
        inhibitory_nodes=inhibitory_nodes,
        excitatory_inputs=excitatory_inputs,
        inhibitory_inputs=inhibitory_inputs,
        edge_counts=edge_counts,
        input_edge_counts=input_edge_counts,
    )


def build_network(
    network_name: str, data_dir: str, price_c: float = 0.8
) -> NetworkBuildResult:
    """Load data and build the network in one step.

    Args:
        network_name: Name of the network to load.
        data_dir: Directory containing network files.
        price_c: Clustering parameter for price_network.

    Returns:
        A NetworkBuildResult containing the constructed network and metadata.
    """
    from network_utils import load_network_data

    (
        nodes_data,
        edges_data,
        num_nodes,
        input_nodes_data,
        input_edges_data,
        num_input_nodes,
    ) = load_network_data(network_name, data_dir)

    result = build_network_from_data(
        nodes_data=nodes_data,
        edges_data=edges_data,
        num_nodes=num_nodes,
        input_nodes_data=input_nodes_data,
        input_edges_data=input_edges_data,
        num_input_nodes=num_input_nodes,
        price_c=price_c,
    )

    # Optional: preserve original logging behavior
    print(
        "Node type distribution: "
        f"EE={result.edge_counts['EE']}, "
        f"EI={result.edge_counts['EI']}, "
        f"IE={result.edge_counts['IE']}, "
        f"II={result.edge_counts['II']}, "
        f"input_exc={result.input_edge_counts['input_EE']}, "
        f"input_inh={result.input_edge_counts['input_II']}"
    )

    return result