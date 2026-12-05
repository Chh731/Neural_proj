"""Centralized project paths and stage-output discovery for the PyNML pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List


def _resolve_project_root() -> Path:
    env_root = os.environ.get("PYNML_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / "01_cell_preparation").exists():
        return repo_root
    cwd = Path.cwd().resolve()
    if (cwd / "01_cell_preparation").exists():
        return cwd
    return repo_root


PROJECT_ROOT: Path = _resolve_project_root()

# Ordered pipeline stage directories
STAGE_DIRS: Dict[str, Path] = {
    "01_cell_preparation": PROJECT_ROOT / "01_cell_preparation",
    "02_network_generation": PROJECT_ROOT / "02_network_generation",
    "03_network_analysis": PROJECT_ROOT / "03_network_analysis",
    "04_graph_and_param_extraction": PROJECT_ROOT / "04_graph_and_param_extraction",
    "05_network_animation": PROJECT_ROOT / "05_network_animation",
    "06_stimuli_simulation": PROJECT_ROOT / "06_stimuli_simulation",
    "07_nest_simulation": PROJECT_ROOT / "07_nest_simulation",
    "08_pynn_mean_field": PROJECT_ROOT / "08_pynn_mean_field",
}

# Stage 01: Cell preparation inputs/outputs
CELL_FILES_DIR: Path = PROJECT_ROOT / "cell_files"
CHANNEL_FILES_DIR: Path = PROJECT_ROOT / "channel_files"
CELL_DATA_DIR: Path = PROJECT_ROOT / "cell_data"
CATALOGED_CELLS_FILE: Path = PROJECT_ROOT / "cataloged_cells.json"

# Stage 02: Network generation inputs/outputs
NET_FILES_DIR: Path = PROJECT_ROOT / "net_files"
SYNAPSE_FILES_DIR: Path = PROJECT_ROOT / "synapses_files"
ANALYSIS_OUT_DIR: Path = PROJECT_ROOT / "analysis_out"

# Stage 03: Network analysis outputs
PLOTS_DIR: Path = PROJECT_ROOT / "plots"

# Stage 04: Graph-tool & parameter extraction outputs
NET_PARAMS_DIR: Path = PROJECT_ROOT / "net_params"
YAML_DIR: Path = PROJECT_ROOT / "yaml"
GT_DIR: Path = PROJECT_ROOT / "gt"
GT_PARAMS_DIR: Path = GT_DIR / "params"

# Stage 06: Stimuli simulation inputs/outputs
STIMULI_DIR: Path = PROJECT_ROOT / "stimuli"
STIMULI_GEN_DIR: Path = PROJECT_ROOT / "stimuli_generation"
THEORETICAL_STIMULI_DIR: Path = PROJECT_ROOT / "theoretical_stimuli_generated"

# Stage 07: NEST simulation outputs
NEST_RESULTS_DIR: Path = PROJECT_ROOT / "nest_simulation_results"
NEST_OPT_RESULTS_DIR: Path = PROJECT_ROOT / "nest_optimization_results"
YAML_NEST_DIR: Path = PROJECT_ROOT / "yaml_nest"
YAML_NEST_PKL_DIR: Path = YAML_NEST_DIR / "pkl_files"

# Stage 08: PyNN & Mean-Field outputs
PYNN_RESULTS_DIR: Path = PROJECT_ROOT / "PyNN_results"
MF_OPTIMIZED_DIR: Path = PROJECT_ROOT / "MF_optimized"
NETWORK_PLOTS_DIR: Path = PROJECT_ROOT / "network_plots"


def discover_network_ids(net_files_dir: Path | None = None) -> List[str]:
    """Return sorted network IDs discovered from ``net_files/*.net.nml``."""
    target = net_files_dir or NET_FILES_DIR
    if not target.exists():
        return []
    return sorted(p.name.removesuffix(".net.nml") for p in target.glob("*.net.nml"))


def get_network_summary_file(network_id: str) -> Path:
    return ANALYSIS_OUT_DIR / network_id / f"{network_id}_summary.json"


def get_network_populations_file(network_id: str) -> Path:
    return ANALYSIS_OUT_DIR / network_id / f"{network_id}_populations.csv"


def get_net_params_file(network_id: str) -> Path:
    return NET_PARAMS_DIR / network_id / f"extracted_{network_id}_pathways_physiology.json"


def get_yaml_params_file(network_id: str) -> Path:
    return YAML_DIR / f"{network_id}_network_params.yaml"


def get_gt_params_file(network_id: str) -> Path:
    return GT_PARAMS_DIR / network_id / f"{network_id}_gt_params.json"


def get_nest_results_pkl(network_id: str) -> Path:
    return YAML_NEST_PKL_DIR / network_id / f"{network_id}_results.pkl"
