# Neural_proj Pipeline Architecture & Reference

This document describes the architecture, Python package API, 3D spatial layout model, unified CLI, and Copilot agent/skill integration for **Neural_proj** (`Chh731/Neural_proj`), built on **pyNeuroML**, **graph-tool**, **NEST**, **NNMT**, and **PyNN**.

---

## 1. High-Level Architecture

The repository combines eight sequential modeling stages (`01_`–`08_`) with an installable Python package (`src/pynml/`), a unified CLI (`pynml-pipeline`), and Copilot automation (`.github/agents/pynml-pipeline.agent.md` and `.agents/skills/pynml-pipeline/SKILL.md`).

```
                      ┌────────────────────────────────────────┐
                      │         src/pynml/ (pynml-proj)        │
                      │  paths │ _loader │ cli │ stage facades │
                      └────┬──────────────────────────────┬────┘
                           │                              │
        ┌──────────────────▼──────────────────┐   ┌───────▼────────┐
        │        8-Stage Pipeline (01–08)     │   │  Copilot Tools │
        │ 01_cell_preparation                 │   │ - Custom Agent │
        │ 02_network_generation (+ spatial)   │   │ - Project Skill│
        │ 03_network_analysis                 │   └────────────────┘
        │ 04_graph_and_param_extraction       │
        │ 05_network_animation                │
        │ 06_stimuli_simulation               │
        │ 07_nest_simulation                  │
        │ 08_pynn_mean_field                  │
        └─────────────────────────────────────┘
```

---

## 2. `pynml` Package Reference (`src/pynml/`)

Installed in editable mode via `pyproject.toml`:

```bash
.pixi/envs/default/bin/python -m pip install -e . --no-deps --no-build-isolation
```

### 2.1 `pynml.paths`
Resolves `PROJECT_ROOT` in order:
1. `PYNML_ROOT` environment variable (if set)
2. Repository root containing `01_cell_preparation/`
3. Current working directory containing `01_cell_preparation/`

Key exported constants and helpers:
- `STAGE_DIRS`: mapping of stage keys (`01_cell_preparation` … `08_pynn_mean_field`) to `Path` objects
- Data/output directories: `CELL_FILES_DIR`, `CHANNEL_FILES_DIR`, `CELL_DATA_DIR`, `NET_FILES_DIR`, `SYNAPSE_FILES_DIR`, `ANALYSIS_OUT_DIR`, `PLOTS_DIR`, `NET_PARAMS_DIR`, `YAML_DIR`, `GT_DIR`, `GT_PARAMS_DIR`, `STIMULI_DIR`, `STIMULI_GEN_DIR`, `THEORETICAL_STIMULI_DIR`, `NEST_RESULTS_DIR`, `NEST_OPT_RESULTS_DIR`, `YAML_NEST_PKL_DIR`, `PYNN_RESULTS_DIR`, `MF_OPTIMIZED_DIR`, `NETWORK_PLOTS_DIR`
- Discovery & lookup functions:
  - `discover_network_ids()` -> sorted list of network IDs from `net_files/*.net.nml`
  - `get_network_summary_file(network_id)`
  - `get_network_populations_file(network_id)`
  - `get_net_params_file(network_id)`
  - `get_yaml_params_file(network_id)`
  - `get_gt_params_file(network_id)`
  - `get_nest_results_pkl(network_id)`

### 2.2 Stage Facade Modules
Each stage has a lazy-loading facade (`src/pynml/_loader.py`) so downstream scripts can import functions without modifying `sys.path`:

| Facade Module | Stage Folder | Key Exports |
|---|---|---|
| `pynml.cells` | `01_cell_preparation` | `cluster_ct_cells`, `cluster_it_cells`, `cluster_pt_cells`, `get_actual_segment_count`, `catalog_cells_by_pattern`, `extract_cell_data` |
| `pynml.network` | `02_network_generation` | `extract_network_dataset`, `extract_thalamic_network_dataset`, `sample_cell_location`, `REGION_POSITIONS`, `LAYER_POSITIONS`, `generate_network`, `generate_regional_network` |
| `pynml.analysis` | `03_network_analysis` | `analysis`, `CC`, `FD`, `MLP`, `clustering`, `conn_Ratio`, `summary_stats` |
| `pynml.extraction` | `04_graph_and_param_extraction` | `nml_utils`, `extract_net_params`, `generate_MF_params`, `nml_graph_builder`, `gt_hierarchy`, `gt_metric`, `gt_sfdp` |
| `pynml.animation` | `05_network_animation` | `build_network`, `load_network_data`, `state_to_rgba`, `draw_gradient_edge`, `animate_3D`, `gt_SIR_ani`, `sirs_ani_general` |
| `pynml.stimuli` | `06_stimuli_simulation` | `get_tms_steady_state_rates`, `get_visual_steady_state_rates`, `get_pain_steady_state_rates`, `animate_stimulation_dynamics` |
| `pynml.nest_sim` | `07_nest_simulation` | `nest_simulation`, `nest_yaml_simulation`, `nest_batch_simulations`, `nest_batch_simulations_improved`, `nest_optimization`, `nnmt_MF`, `read_results`, `read_spiketimes` |
| `pynml.pynn_mf` | `08_pynn_mean_field` | `pynn_MF`, `MF_optimization`, `pynn_plot` |

---

## 3. Biologically Symbolized 3D Spatial Layout (`02_network_generation/spatial_layout.py`)

Both `generate_network.py` and `generate_regional_network.py` assign NeuroML `<location x y z>` coordinates using `pynml.network.sample_cell_location(cell_id, layer_id, region_id=..., rng=...)`:

- **Cortical laminar depth (`y` in µm, pia at `1450` µm)**:
  - `L1`: `1285 – 1450`
  - `L23`: `900 – 1285`
  - `L4`: `700 – 900`
  - `L5`: `350 – 700`
  - `L6`: `0 – 350`
  - `_TPC_L1_` and `_TPC_L4_` pyramidal subtypes receive sub-layer depth bias.
- **Subcortical thalamic nuclei (`y < -150` µm, separated by an internal-capsule gap and `z` offsets)**:
  - `TCs_core`: `y = -350 to -150`, `z_offset = 0`
  - `TCs_matrix`: `y = -550 to -370`, `z_offset = +120`
  - `TCs_intralaminar`: `y = -750 to -590`, `z_offset = -120`
- **Thalamic reticular shell vs. relay core**:
  - `nRT*` neurons are placed in an outer dorsal/lateral shell (`0.65R – 1.0R`, upper nuclear `y`).
  - `TCR*` relay neurons are placed in the inner core (`0 – 0.75R`).
- **Regional columns (`REGION_POSITIONS`, symmetric across midline `x = 0`)**:
  - Left hemisphere: `S1a` (`-1350`), `M1a` (`-900`), `M2a` (`-450`)
  - Right hemisphere: `M2b` (`+100`), `M1b` (`+500`), `S1b` (`+950`)
  - Excitatory somata are concentrated within `0.85R` of the cylindrical column; interneurons span `1.0R`.

---

## 4. Unified CLI (`pynml.cli`)

Entry points:
- `.pixi/envs/default/bin/pynml-pipeline <subcommand>`
- `.pixi/envs/default/bin/python -m pynml <subcommand>`

Subcommands:
- `list`: Displays all 8 pipeline stages and directory status.
- `status [--model <NET>]`: Reports artifact availability (`NML`, `Summary`, `Params`, `YAML`, `GT`, `NEST`) across discovered networks.
- `run --stages <S...> [options]`:
  - `--stages`: Comma- or space-separated stage numbers or names (e.g., `2,3,4,7` or `02_network_generation`).
  - `--model <NET>`: Target network model (auto-selects single vs. regional generator in Stage 02).
  - `--regional`: Force regional generator in Stage 02.
  - `--dry-run`: Print resolved commands without running them.
  - `--skip-checks`: Bypass upstream artifact checks.
  - `--make-gif`: Export GIF in Stage 05 (`animate_3D.py`).
  - `--stimulus {tms,visual,pain,animate,all}`: Select Stage 06 stimulus script(s).
  - `--output <PATH>`, `--scale-factor <FLOAT>`, `--short`: Stage 07 single-network NEST options.

---

## 5. Copilot Agent & Skill

- **Custom Agent**: `.github/agents/pynml-pipeline.agent.md` (`@pynml-pipeline`) — enforces Pixi Python usage, `pynml.*` imports, upstream prerequisite checks, and safe scaled NEST smoke tests.
- **Project Skill**: `.agents/skills/pynml-pipeline/SKILL.md` — teaches any Copilot session the stage dependencies, commands, and guardrails.
