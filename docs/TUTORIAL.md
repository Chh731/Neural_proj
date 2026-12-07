# Neural_proj Pipeline Tutorial

This step-by-step tutorial walks through inspecting the pipeline, running a fast NEST smoke test, generating a NeuroML2 network with biologically symbolized 3D coordinates, importing stage modules in Python, and using the Copilot agent/skill.

---

## Prerequisites

1. **Open the repository root**:
   ```bash
   cd /path/to/Neural_proj
   ```
2. **Verify Pixi Python and `pynml-pipeline` CLI**:
   ```bash
   .pixi/envs/default/bin/python --version
   .pixi/envs/default/bin/pynml-pipeline list
   ```
   If `pynml-pipeline` is not yet installed in editable mode:
   ```bash
   .pixi/envs/default/bin/python -m pip install -e . --no-deps --no-build-isolation
   ```

---

## Step 1: Inspect Available Stages & Artifacts

Check which networks and intermediate outputs are currently present:

```bash
.pixi/envs/default/bin/pynml-pipeline status
```

To inspect a single network (for example, `CTC` or `iT`):

```bash
.pixi/envs/default/bin/pynml-pipeline status --model CTC
```

If you are running from outside the repository directory, set `PYNML_ROOT`:

```bash
PYNML_ROOT=/path/to/Neural_proj /path/to/Neural_proj/.pixi/envs/default/bin/pynml-pipeline status --model CTC
```

---

## Step 2: Preview a Multi-Stage Run (`--dry-run`)

Before executing heavy stages, preview the exact commands and prerequisite checks for stages `2 → 3 → 4 → 7`:

```bash
.pixi/envs/default/bin/pynml-pipeline run --stages 2,3,4,7 --model CTC --dry-run
```

---

## Step 3: Run a Fast NEST Spiking Simulation (Stage 07)

Run a quick, scaled-down (`5%` population size, short duration) NEST simulation on the `iT` thalamic network and save the output under `/tmp/`:

```bash
.pixi/envs/default/bin/pynml-pipeline run \
    --stages 7 \
    --model iT \
    --scale-factor 0.05 \
    --short \
    --output /tmp/iT_spiketimes.pkl
```

Inspect the resulting firing rates and E/I ratio with `read_results.py`:

```bash
.pixi/envs/default/bin/python 07_nest_simulation/read_results.py /tmp/iT_results.pkl
```

Clean up temporary files when finished:

```bash
rm -f /tmp/iT_spiketimes.pkl /tmp/iT_results.pkl
```

---

## Step 4: Generate a Network & Extract Parameters (Stages 02 → 04)

> **Note**: Requires `cell_files/*.cell.nml` and `channel_files/` in the repository.

1. **Generate a NeuroML2 network** (single model `CTC` or regional model `M1S1`):
   ```bash
   .pixi/envs/default/bin/pynml-pipeline run --stages 2 --model CTC
   # Or regional:
   .pixi/envs/default/bin/pynml-pipeline run --stages 2 --model M1S1
   ```
   This writes `net_files/<MODEL>.net.nml` with biologically symbolized 3D `(x, y, z)` coordinates and exports population/projection summaries to `analysis_out/<MODEL>/`.

2. **Run structural analysis and parameter extraction**:
   ```bash
   .pixi/envs/default/bin/pynml-pipeline run --stages 3,4 --model CTC
   ```
   This produces plots in `plots/`, physiological pathway JSONs in `net_params/CTC/`, and NEST/mean-field config in `yaml/CTC_network_params.yaml`.

---

## Step 5: Use Cross-Stage Imports in Your Own Python Scripts

Because `pynml` is installed as an editable package, your scripts and notebooks can import directly from any stage:

```python
import random
from pynml import paths, cells, network, extraction

# 1. Discover available networks and resolve paths
print("Networks:", paths.discover_network_ids())
print("CTC YAML:", paths.get_yaml_params_file("CTC"))

# 2. Sample biologically symbolized 3D coordinates (Stage 02)
rng = random.Random(42)
l5_pos = network.sample_cell_location("L5_TTPC1_cADpyr232", "L5", region_id="M1a", rng=rng)
nrt_pos = network.sample_cell_location("nRTc", "TCs_core", region_id="S1b", rng=rng)
tcr_pos = network.sample_cell_location("TCRc", "TCs_core", region_id="S1b", rng=rng)
print("L5 soma (um):", l5_pos)
print("nRTc shell (um):", nrt_pos)
print("TCRc core (um):", tcr_pos)

# 3. Use Stage 04 utilities
pop_type = extraction.nml_utils.get_pop_type("L5_TTPC1_cADpyr232")
print("Population type:", pop_type)
```

---

## Step 6: Run via Copilot Agent or Skill

- **Custom Agent**: Mention `@pynml-pipeline` in VS Code / Copilot to run prerequisite-checked stages or debug pipeline outputs.
- **Skill**: Ask Copilot to run or extend any part of the NeuroML / NEST / PyNN pipeline; `.agents/skills/pynml-pipeline/SKILL.md` provides the stage map, interpreter rules, and safety guardrails automatically.

---

## Troubleshooting

- **Missing upstream file error**: Run `pynml-pipeline status --model <NET>` to see which stage output is missing, then run that stage first (or pass `--skip-checks` if intentionally testing).
- **Running from outside the repo**: Export `PYNML_ROOT=/path/to/Neural_proj` so `pynml.paths` resolves the stage and data directories correctly.
- **Slow full-scale NEST runs**: Always validate changes with `--scale-factor 0.05 --short` before running full-scale batch simulations.
