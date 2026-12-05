"""Unified CLI runner for the 8-stage PyNML cortical-thalamic pipeline."""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .paths import (
    ANALYSIS_OUT_DIR,
    CATALOGED_CELLS_FILE,
    CELL_FILES_DIR,
    NET_FILES_DIR,
    PROJECT_ROOT,
    STAGE_DIRS,
    YAML_DIR,
    discover_network_ids,
    get_gt_params_file,
    get_nest_results_pkl,
    get_net_params_file,
    get_network_summary_file,
    get_yaml_params_file,
)

SINGLE_MODELS = {
    "C2T",
    "CTC",
    "iC",
    "iT",
    "T2C",
    "TC2CT",
    "TC2PT",
    "TC2IT4_IT2CT",
    "TC2IT2PTCT",
    "PT",
    "CT",
    "IT",
}

REGIONAL_MODELS = {
    "M1a",
    "M1b",
    "M2a",
    "M2b",
    "S1a",
    "S1b",
    "M1",
    "M2",
    "S1",
    "M2aM1a",
    "M2aM1aS1a",
    "M1aS1a",
    "S1bM1b",
    "M1bM2b",
    "S1bM1bM2b",
    "M1S1",
    "M2M1",
    "M2M1S1",
}


@dataclass(frozen=True)
class StageSpec:
    number: int
    key: str
    description: str


STAGES: Tuple[StageSpec, ...] = (
    StageSpec(1, "01_cell_preparation", "Extract cell metadata, catalog cell types, and cluster subtypes"),
    StageSpec(2, "02_network_generation", "Generate NeuroML2 networks and export summary statistics"),
    StageSpec(3, "03_network_analysis", "Run structural network analysis and generate plots"),
    StageSpec(4, "04_graph_and_param_extraction", "Extract physiological pathway params and generate MF YAMLs"),
    StageSpec(5, "05_network_animation", "Generate 3D/SIRS graph-tool network animations"),
    StageSpec(6, "06_stimuli_simulation", "Simulate TMS, visual, and pain stimuli in NEST"),
    StageSpec(7, "07_nest_simulation", "Run NEST spiking network simulations and inspect results"),
    StageSpec(8, "08_pynn_mean_field", "Run PyNN mean-field optimization and comparison plotting"),
)

_STAGE_BY_TOKEN: Dict[str, StageSpec] = {}
for _s in STAGES:
    _STAGE_BY_TOKEN[str(_s.number)] = _s
    _STAGE_BY_TOKEN[f"{_s.number:02d}"] = _s
    _STAGE_BY_TOKEN[_s.key] = _s
    _STAGE_BY_TOKEN[_s.key.split("_", 1)[1]] = _s


def resolve_stage(token: str) -> StageSpec:
    cleaned = token.strip()
    if cleaned in _STAGE_BY_TOKEN:
        return _STAGE_BY_TOKEN[cleaned]
    raise ValueError(
        f"Unknown stage {token!r}. Valid stages: {', '.join(f'{s.number} ({s.key})' for s in STAGES)}"
    )


def _check_prerequisites(stage: StageSpec, model: Optional[str]) -> List[str]:
    missing: List[str] = []
    if stage.number == 1:
        if not CELL_FILES_DIR.exists():
            missing.append(str(CELL_FILES_DIR))
    elif stage.number == 2:
        if not CELL_FILES_DIR.exists():
            missing.append(str(CELL_FILES_DIR))
    elif stage.number == 3:
        if model:
            summary = get_network_summary_file(model)
            if not summary.exists():
                missing.append(str(summary))
        elif not ANALYSIS_OUT_DIR.exists():
            missing.append(str(ANALYSIS_OUT_DIR))
    elif stage.number == 4:
        if model:
            nml = NET_FILES_DIR / f"{model}.net.nml"
            summary = get_network_summary_file(model)
            if not nml.exists():
                missing.append(str(nml))
            if not summary.exists():
                missing.append(str(summary))
        elif not NET_FILES_DIR.exists():
            missing.append(str(NET_FILES_DIR))
    elif stage.number == 5:
        if model:
            gt_file = get_gt_params_file(model)
            if not gt_file.exists():
                missing.append(str(gt_file))
    elif stage.number == 6:
        sim_yaml = YAML_DIR / "simulation_params.yaml"
        if not sim_yaml.exists():
            missing.append(str(sim_yaml))
    elif stage.number == 7:
        if model:
            yaml_file = get_yaml_params_file(model)
            if not yaml_file.exists():
                missing.append(str(yaml_file))
    elif stage.number == 8:
        if not YAML_DIR.exists():
            missing.append(str(YAML_DIR))
    return missing


def _build_stage_commands(stage: StageSpec, args: argparse.Namespace) -> List[List[str]]:
    py = sys.executable
    d = STAGE_DIRS[stage.key]
    model: Optional[str] = args.model

    if stage.number == 1:
        return [
            [py, str(d / "extract_cell_data.py")],
            [py, str(d / "catalog_cells_by_pattern.py")],
            [py, str(d / "cluster_it_cells.py")],
            [py, str(d / "cluster_pt_cells.py")],
            [py, str(d / "cluster_ct_cells.py")],
        ]

    if stage.number == 2:
        if not model:
            raise ValueError("Stage 2 requires --model (e.g. --model CTC or --model M1S1)")
        is_regional = args.regional or (model in REGIONAL_MODELS)
        if is_regional:
            return [[py, str(d / "generate_regional_network.py"), "--model", model]]
        if model not in SINGLE_MODELS:
            raise ValueError(
                f"Unknown model {model!r}. Single: {sorted(SINGLE_MODELS)}; Regional: {sorted(REGIONAL_MODELS)}"
            )
        return [[py, str(d / "generate_network.py"), "--model", model]]

    if stage.number == 3:
        cmd = [py, str(d / "analysis.py")]
        if model:
            cmd.extend(["--basename", model])
        else:
            cmd.append("--all")
        return [cmd]

    if stage.number == 4:
        extract_cmd = [py, str(d / "extract_net_params.py")]
        if model:
            extract_cmd.extend(["--basename", model])
        else:
            extract_cmd.append("--all")
        return [extract_cmd, [py, str(d / "generate_MF_params.py")]]

    if stage.number == 5:
        cmd = [py, str(d / "animate_3D.py")]
        if model:
            cmd.extend(["--model", model])
        if args.make_gif:
            cmd.append("--make-gif")
        return [cmd]

    if stage.number == 6:
        stim = args.stimulus
        mapping = {
            "tms": [py, str(d / "TMS_stimuli_simulation.py")],
            "visual": [py, str(d / "Visual_stimuli_simulation.py")],
            "pain": [py, str(d / "Pain_stimuli_simulation.py")],
            "animate": [py, str(d / "animate_stimulation_dynamics.py")],
        }
        if stim == "all":
            return [mapping["tms"], mapping["visual"], mapping["pain"], mapping["animate"]]
        return [mapping[stim]]

    if stage.number == 7:
        if model:
            yaml_file = str(get_yaml_params_file(model))
            cmd = [py, str(d / "nest_yaml_simulation.py"), yaml_file]
            if args.output:
                cmd.append(args.output)
            if args.scale_factor is not None:
                cmd.extend(["--scale-factor", str(args.scale_factor)])
            if args.short:
                cmd.append("--short")
            return [cmd]
        return [[py, str(d / "nest_batch_simulations_improved.py")]]

    if stage.number == 8:
        return [
            [py, str(d / "MF_optimization.py")],
            [py, str(d / "pynn_plot.py")],
        ]

    raise ValueError(f"Unsupported stage number: {stage.number}")


def cmd_list(_: argparse.Namespace) -> int:
    print("PyNML Pipeline Stages:")
    for s in STAGES:
        exists = "ok" if STAGE_DIRS[s.key].exists() else "MISSING"
        print(f"  {s.number:02d}  {s.key:30s} [{exists}] - {s.description}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    nets = [args.model] if args.model else discover_network_ids()
    if not nets:
        print("No networks found in net_files/.")
        return 0

    print(f"Pipeline artifact status ({len(nets)} network(s)):")
    print(f"  cataloged_cells.json: {'yes' if CATALOGED_CELLS_FILE.exists() else 'no'}")
    print(f"  {'Network':24s} {'NML':4s} {'Summary':7s} {'Params':6s} {'YAML':5s} {'GT':4s} {'NEST':5s}")
    print("  " + "-" * 60)
    for net in nets:
        has_nml = "yes" if (NET_FILES_DIR / f"{net}.net.nml").exists() else "no"
        has_sum = "yes" if get_network_summary_file(net).exists() else "no"
        has_prm = "yes" if get_net_params_file(net).exists() else "no"
        has_yml = "yes" if get_yaml_params_file(net).exists() else "no"
        has_gt = "yes" if get_gt_params_file(net).exists() else "no"
        has_nst = "yes" if get_nest_results_pkl(net).exists() else "no"
        print(f"  {net:24s} {has_nml:4s} {has_sum:7s} {has_prm:6s} {has_yml:5s} {has_gt:4s} {has_nst:5s}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    raw_tokens = []
    for item in args.stages:
        raw_tokens.extend(item.split(","))
    stages = [resolve_stage(tok) for tok in raw_tokens if tok.strip()]
    if not stages:
        raise ValueError("No stages specified.")

    for stage in stages:
        print(f"\n==> Stage {stage.number:02d}: {stage.key}")
        if not args.skip_checks:
            missing = _check_prerequisites(stage, args.model)
            if missing:
                msg = f"Missing prerequisites for stage {stage.number:02d}: {', '.join(missing)}"
                if args.dry_run:
                    print(f"  [WARN] {msg}")
                else:
                    raise FileNotFoundError(msg)

        cmds = _build_stage_commands(stage, args)
        for cmd in cmds:
            pretty = " ".join(cmd)
            print(f"  $ {pretty}")
            if not args.dry_run:
                subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pynml",
        description="Unified CLI runner for the 8-stage PyNML cortical-thalamic pipeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List all 8 pipeline stages")
    p_list.set_defaults(func=cmd_list)

    p_status = sub.add_parser("status", help="Inspect generated artifacts across stages")
    p_status.add_argument("--model", help="Optional network ID to inspect (default: all)")
    p_status.set_defaults(func=cmd_status)

    p_run = sub.add_parser("run", help="Run one or more pipeline stages in sequence")
    p_run.add_argument(
        "--stages",
        nargs="+",
        required=True,
        help="Stage numbers or names (e.g. --stages 2 3 4 or --stages 2,3,4,7)",
    )
    p_run.add_argument("--model", help="Network model ID (e.g. CTC, iT, M1S1)")
    p_run.add_argument("--regional", action="store_true", help="Force regional generator in stage 02")
    p_run.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    p_run.add_argument("--skip-checks", action="store_true", help="Skip prerequisite artifact checks")
    p_run.add_argument("--make-gif", action="store_true", help="Stage 05: export GIF in animate_3D.py")
    p_run.add_argument(
        "--stimulus",
        choices=["tms", "visual", "pain", "animate", "all"],
        default="animate",
        help="Stage 06: which stimulus script to run (default: animate)",
    )
    p_run.add_argument("--output", help="Stage 07: output pickle path for single-network NEST run")
    p_run.add_argument("--scale-factor", type=float, help="Stage 07: population scale factor (e.g. 0.05)")
    p_run.add_argument("--short", action="store_true", help="Stage 07: run short NEST simulation")
    p_run.set_defaults(func=cmd_run)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
