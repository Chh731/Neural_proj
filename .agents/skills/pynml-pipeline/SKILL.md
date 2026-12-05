---
name: pynml-pipeline
description: "Run, validate, and extend the 8-stage PyNML cortical-thalamic NeuroML2 pipeline (01_cell_preparation through 08_pynn_mean_field). Use when generating NeuroML networks, running structural or graph-tool analysis, extracting physiological/YAML parameters, animating 3D/SIRS dynamics, simulating TMS/visual/pain stimuli, running NEST spiking simulations, or validating PyNN/NNMT mean-field approximations."
---

# PyNML Cortical-Thalamic Pipeline Skill

## Environment & Package Rules

1. **Interpreter**: Always run from the repository root using `.pixi/envs/default/bin/python` (or `.pixi/envs/default/bin/pynml-pipeline` for the unified CLI; set `PYNML_ROOT` if running from another directory).
2. **Cross-stage imports**: Import modules and paths via the editable `pynml` package (`src/pynml/`) rather than `sys.path.insert(...)`:
   - `pynml.paths`: `PROJECT_ROOT`, `STAGE_DIRS`, `NET_FILES_DIR`, `ANALYSIS_OUT_DIR`, `NET_PARAMS_DIR`, `YAML_DIR`, `YAML_NEST_PKL_DIR`, `discover_network_ids()`, `get_network_summary_file()`, `get_net_params_file()`, `get_yaml_params_file()`, `get_gt_params_file()`, `get_nest_results_pkl()`
   - `pynml.cells` (`01_cell_preparation`)
   - `pynml.network` (`02_network_generation`, including `sample_cell_location`, `REGION_POSITIONS`, `LAYER_POSITIONS`)
   - `pynml.analysis` (`03_network_analysis`)
   - `pynml.extraction` (`04_graph_and_param_extraction`)
   - `pynml.animation` (`05_network_animation`)
   - `pynml.stimuli` (`06_stimuli_simulation`)
   - `pynml.nest_sim` (`07_nest_simulation`)
   - `pynml.pynn_mf` (`08_pynn_mean_field`)

## Stage Dependency & Run Reference

Verify upstream inputs exist before running a downstream stage.

| Stage | Folder | Key Commands | Inputs | Outputs |
|---|---|---|---|---|
| 01 | `01_cell_preparation/` | `extract_cell_data.py`, `catalog_cells_by_pattern.py`, `cluster_{ct,it,pt}_cells.py` | `cell_files/*.cell.nml`, `channel_files/` | `cataloged_cells.json`, `cell_data/*.csv` |
| 02 | `02_network_generation/` | `generate_network.py --model <M>`, `generate_regional_network.py --model <M>` | `cell_files/`, `channel_files/`, Stage 01 | `net_files/<M>.net.nml`, `synapses_files/`, `analysis_out/<M>/` |
| 03 | `03_network_analysis/` | `analysis.py --basename <M>` (or `--all`) | `analysis_out/<M>/` | `plots/` |
| 04 | `04_graph_and_param_extraction/` | `extract_net_params.py --basename <M>` (or `--all`), `generate_MF_params.py` | `net_files/<M>.net.nml`, `analysis_out/<M>/` | `net_params/<M>/`, `yaml/<M>_network_params.yaml`, `gt/` |
| 05 | `05_network_animation/` | `animate_3D.py --model <M> --make-gif`, `gt_SIR_ani.py`, `sirs_ani_general.py` | `gt/params/<M>/<M>_gt_params.json` | Frames / `.mp4` / `.gif` |
| 06 | `06_stimuli_simulation/` | `TMS_stimuli_simulation.py`, `Visual_stimuli_simulation.py`, `Pain_stimuli_simulation.py`, `animate_stimulation_dynamics.py` | `yaml/simulation_params.yaml`, `net_files/` | `stimuli_generation/*.png`, `stimulation_dynamics.gif` |
| 07 | `07_nest_simulation/` | `nest_yaml_simulation.py <yaml> <out.pkl> [--scale-factor N --short]`, `nest_batch_simulations_improved.py`, `nnmt_MF.py`, `read_results.py <results.pkl>` | `yaml/<M>_network_params.yaml`, `net_params/`, `analysis_out/` | `yaml_nest/pkl_files/<M>/`, `nest_simulation_results/` |
| 08 | `08_pynn_mean_field/` | `pynn_MF.py`, `MF_optimization.py`, `pynn_plot.py` | `yaml/<M>_network_params.yaml`, `yaml_nest/pkl_files/`, `nest_optimization_results/` | `PyNN_results/`, `MF_optimized/`, `network_plots/` |

## Guardrails

- **Spatial coordinates (Stage 02)**: Always use `pynml.network.sample_cell_location(cell_id, layer_id, region_id=..., rng=...)` from `02_network_generation/spatial_layout.py` for cortical laminar depths (`L6`–`L1`), thalamic `TCR*` relay core vs. `nRT*` reticular shell, and non-overlapping regional columns (`S1a`–`S1b`).
- **Smoke-testing NEST (Stage 07)**: Use `--scale-factor 0.05 --short` with output under `/tmp/` before running full-scale simulations, and clean up `/tmp/` artifacts afterward.
- **Stimuli sweeps (Stage 06)**: Each stimulus script runs NEST parameter sweeps; run individual scripts or confirm scope before launching all sweeps.
- **Post-run checks**: Confirm expected output files exist and summarize key metrics (e.g., via `07_nest_simulation/read_results.py` or `pynml.paths` lookups).
