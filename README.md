# Neural_proj: Cortical-Thalamic Network Pipeline

An end-to-end computational neuroscience pipeline built on **pyNeuroML**, **graph-tool**, **NEST**, **NNMT**, and **PyNN** for constructing biologically grounded cortical-thalamic NeuroML2 networks, analyzing their structure and graph-theoretic properties, visualizing 3D/SIRS dynamics, simulating external stimuli (TMS, visual, pain), running spiking network simulations in NEST, and validating/optimizing mean-field approximations.

---

## Documentation & Tutorial

- **[Architecture & API Reference](docs/ARCHITECTURE.md)** — Package structure (`src/pynml/`), stage-by-stage specifications, 3D spatial layout model, unified CLI, and Copilot agent/skill details.
- **[Step-by-Step Tutorial](docs/TUTORIAL.md)** — Hands-on walkthrough for inspecting status, running scaled NEST smoke tests, generating networks, and importing stages in Python.

---

## Environment Setup

The repository uses [Pixi](https://pixi.sh/) (Python 3.13, `graph-tool`, `nest-simulator`, `numba`, `seaborn`, `pyneuroml`, `nnmt`, `pyNN`) and an editable `pynml` package (`src/pynml/`) that connects all pipeline stages.

```bash
# Install the local pynml package in editable mode (already installed in .pixi env)
.pixi/envs/default/bin/python -m pip install -e . --no-deps --no-build-isolation
```

Run all commands from the repository root using `.pixi/envs/default/bin/python` (or `pixi run python`).

---

## Pipeline Stages & How to Run

The pipeline is organized into 8 sequential stages (`01_`–`08_`), where later stages consume both the data outputs and Python modules of earlier stages:

```
01_cell_preparation ──▶ 02_network_generation ──▶ 03_network_analysis
                                │                        │
                                ▼                        ▼
                    04_graph_and_param_extraction ◀──────┘
                       │                │
                       ▼                ▼
           05_network_animation    07_nest_simulation ◀── 06_stimuli_simulation
                                        │
                                        ▼
                                08_pynn_mean_field
```

### Stage 01 — `01_cell_preparation/`
Extracts morphology/segment metadata from `cell_files/*.cell.nml`, catalogs cortical/thalamic cell types (`PT`, `IT`, `CT`, `TC`), clusters subtypes, and runs single-cell NeuroML examples (`sim_*.py`).

- **Inputs**: `cell_files/*.cell.nml`, `channel_files/`
- **Outputs**: `cataloged_cells.json`, `cell_data/*.csv`
- **Run**:
  ```bash
  .pixi/envs/default/bin/python 01_cell_preparation/extract_cell_data.py
  .pixi/envs/default/bin/python 01_cell_preparation/catalog_cells_by_pattern.py
  .pixi/envs/default/bin/python 01_cell_preparation/cluster_it_cells.py
  ```

### Stage 02 — `02_network_generation/`
Builds NeuroML2 network models (`.net.nml`) and synapses using clustered cells from Stage 01, assigns biologically symbolized 3D soma coordinates via `spatial_layout.py` (laminar cortical depths `L1`–`L6`, subcortical thalamic `TCR*` relay core vs. `nRT*` reticular shell, and non-overlapping regional columns `S1a`–`S1b`), and exports summary CSV/JSON datasets.

- **Inputs**: `cell_files/`, `channel_files/`, Stage 01 clustering helpers
- **Outputs**: `net_files/*.net.nml`, `synapses_files/`, `analysis_out/<NET>/`
- **Run**:
  ```bash
  # Single cortical-thalamic model (e.g., C2T, CTC, iC, iT, T2C, TC2CT, ...)
  .pixi/envs/default/bin/python 02_network_generation/generate_network.py --model CTC

  # Regional cortical-thalamic models (e.g., M1a, S1a, M1S1, M2M1S1, or --all)
  .pixi/envs/default/bin/python 02_network_generation/generate_regional_network.py --model M1S1
  ```

### Stage 03 — `03_network_analysis/`
Computes structural statistics, clustering, degree/connectivity ratios, and publication plots from `analysis_out/`.

- **Inputs**: `analysis_out/<NET>/*`
- **Outputs**: `plots/`
- **Run**:
  ```bash
  .pixi/envs/default/bin/python 03_network_analysis/analysis.py --all
  # Or for a single network:
  .pixi/envs/default/bin/python 03_network_analysis/analysis.py --basename CTC
  ```

### Stage 04 — `04_graph_and_param_extraction/`
Builds `graph-tool` graphs from `net_files/*.net.nml`, computes graph metrics/hierarchies/SFDP layouts, extracts physiological pathway parameters into `net_params/`, and generates NEST/mean-field YAML configs into `yaml/`.

- **Inputs**: `net_files/*.net.nml`, `analysis_out/<NET>/`
- **Outputs**: `net_params/<NET>/extracted_<NET>_pathways_physiology.json`, `yaml/<NET>_network_params.yaml`, `gt/`
- **Run**:
  ```bash
  .pixi/envs/default/bin/python 04_graph_and_param_extraction/extract_net_params.py --all
  .pixi/envs/default/bin/python 04_graph_and_param_extraction/generate_MF_params.py
  ```

### Stage 05 — `05_network_animation/`
Generates 2D/3D dynamic, SIRS epidemic, and E/I `graph-tool` + `matplotlib` network animations from `gt/params/`.

- **Inputs**: `gt/params/<NET>/<NET>_gt_params.json`
- **Outputs**: Animation frames / MP4 / GIFs
- **Run**:
  ```bash
  .pixi/envs/default/bin/python 05_network_animation/animate_3D.py --help
  .pixi/envs/default/bin/python 05_network_animation/animate_3D.py --model CTC --make-gif
  ```

### Stage 06 — `06_stimuli_simulation/`
Simulates external stimulation protocols (TMS waveforms, sinusoidal visual, and pain stimuli) in NEST and animates stimulation-driven network rate modulation.

- **Inputs**: `yaml/simulation_params.yaml`, `net_files/`
- **Outputs**: `stimuli_generation/*.png`, `stimulation_dynamics.gif`
- **Run**:
  ```bash
  .pixi/envs/default/bin/python 06_stimuli_simulation/TMS_stimuli_simulation.py
  .pixi/envs/default/bin/python 06_stimuli_simulation/Visual_stimuli_simulation.py
  .pixi/envs/default/bin/python 06_stimuli_simulation/Pain_stimuli_simulation.py
  .pixi/envs/default/bin/python 06_stimuli_simulation/animate_stimulation_dynamics.py
  ```

### Stage 07 — `07_nest_simulation/`
Runs spiking neural network simulations in NEST from `yaml/*_network_params.yaml` (single or batch), runs NNMT mean-field analysis (`nnmt_MF.py`), and inspects saved pickle results.

- **Inputs**: `yaml/<NET>_network_params.yaml`, `net_params/`, `analysis_out/`
- **Outputs**: `yaml_nest/pkl_files/<NET>/`, `nest_simulation_results/`, `nest_optimization_results/`
- **Run**:
  ```bash
  # Quick scaled test run on a single network
  .pixi/envs/default/bin/python 07_nest_simulation/nest_yaml_simulation.py \
      yaml/iT_network_params.yaml /tmp/iT_spiketimes.pkl --scale-factor 0.05 --short

  # Batch run across networks
  .pixi/envs/default/bin/python 07_nest_simulation/nest_batch_simulations_improved.py

  # Inspect saved results
  .pixi/envs/default/bin/python 07_nest_simulation/read_results.py yaml_nest/pkl_files/CTC/CTC_results.pkl
  ```

### Stage 08 — `08_pynn_mean_field/`
Runs PyNN mean-field simulations (`pynn_MF.py`), optimizes mean-field predictions against NEST spiking results (`MF_optimization.py`), and generates comparison plots (`pynn_plot.py`).

- **Inputs**: `yaml/<NET>_network_params.yaml`, `yaml_nest/pkl_files/`, `nest_optimization_results/`, `theoretical_stimuli_generated/stimuli_config.json`
- **Outputs**: `PyNN_results/`, `MF_optimized/`, `network_plots/`
- **Run**:
  ```bash
  .pixi/envs/default/bin/python 08_pynn_mean_field/MF_optimization.py
  .pixi/envs/default/bin/python 08_pynn_mean_field/pynn_plot.py
  ```

---

## Importing Across Stages (`pynml` Package)

Scripts and notebooks can import functions, modules, and shared paths from any stage directly via the `pynml` package (`src/pynml/`):

```python
from pynml import paths, cells, network, analysis, extraction, animation, stimuli, nest_sim, pynn_mf

# Centralized paths and stage-output lookups
net_ids = paths.discover_network_ids()
yaml_path = paths.get_yaml_params_file("CTC")

# Stage 01 & 02 helpers
_, it_records = cells.cluster_it_cells(cell_filenames)
x, y, z = network.sample_cell_location("L5_TTPC1_cADpyr232", "L5", region_id="M1a")

# Stage 05 & 06 helpers
g = animation.build_network("CTC")
tms_rates = stimuli.get_tms_steady_state_rates()
```