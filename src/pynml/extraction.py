"""Stage 04: Graph-tool visualization, parameter extraction, and MF YAML generation."""

from __future__ import annotations

from ._loader import load_stage_module

_STAGE = "04_graph_and_param_extraction"

_SUBMODULES = {
    "extract_net_params",
    "generate_MF_params",
    "nml_graph_builder",
    "gt_hierarchy",
    "gt_metric",
    "gt_sfdp",
}


def __getattr__(name: str):
    if name == "nml_utils":
        return load_stage_module(_STAGE, "utils/nml_utils", alias="pynml._stages.04_graph_and_param_extraction.nml_utils")
    if name in _SUBMODULES:
        return load_stage_module(_STAGE, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["nml_utils", *sorted(_SUBMODULES)]
