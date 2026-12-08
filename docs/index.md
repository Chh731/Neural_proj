# Neural_proj: Cortical-Thalamic Network Pipeline

An end-to-end computational neuroscience pipeline built on **pyNeuroML**, **graph-tool**, **NEST**, **NNMT**, and **PyNN** for constructing biologically grounded cortical-thalamic NeuroML2 networks, analyzing their structure and graph-theoretic properties, visualizing 3D/SIRS dynamics, simulating external stimuli (TMS, visual, pain), running spiking network simulations in NEST, and validating/optimizing mean-field approximations.

---

## Pipeline Overview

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

## Key Features

- **8 Sequential Stages (`01_`–`08_`)**: From NeuroML2 cell cataloging/clustering to NEST spiking simulations and PyNN/NNMT mean-field optimization.
- **Biologically Symbolized 3D Spatial Layout**: Non-overlapping cortical layers (`L1`–`L6`), subcortical thalamic nuclei (`TCR*` relay core vs. `nRT*` reticular shell), and symmetric regional columns (`S1a`–`S1b`).
- **Unified CLI & Python Package**: Run any stage via `pynml-pipeline` (`python -m pynml`) or import stage helpers directly from `pynml`.
- **Reproducible Environments**: Locked `Pixi` environment, `Dockerfile` (`ghcr.io/chh731/neural_proj`), and Copilot agent/skill automation.

## Quick Start

```bash
# Install editable package in the Pixi environment
.pixi/envs/default/bin/python -m pip install -e . --no-deps --no-build-isolation

# List pipeline stages & inspect generated artifacts
.pixi/envs/default/bin/pynml-pipeline list
.pixi/envs/default/bin/pynml-pipeline status --model CTC

# Run a quick scaled NEST smoke test (Stage 07)
.pixi/envs/default/bin/pynml-pipeline run \
    --stages 7 --model iT --scale-factor 0.05 --short --output /tmp/iT_spiketimes.pkl
```

## Documentation

- **[Step-by-Step Tutorial](TUTORIAL.md)** — Hands-on walkthrough for running stages, scaled NEST smoke tests, and cross-stage Python imports.
- **[Architecture & API Reference](ARCHITECTURE.md)** — Detailed reference for `src/pynml/`, `spatial_layout.py`, CLI options, and Copilot agent/skill integration.
- **[Hosting & Sponsors](HOSTING.md)** — Container deployment (`pynml-server`), GitHub Marketplace webhook setup, and Open Source Collective / Sponsors links.

## Support & Citation

- **Repository**: <https://github.com/Chh731/Neural_proj>
- **License**: MIT License
- **Sponsor**: <https://opencollective.com/neural-proj>
