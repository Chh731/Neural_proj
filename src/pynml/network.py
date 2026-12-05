"""Stage 02: NeuroML network generation and shared network statistics."""

from __future__ import annotations

from ._loader import load_stage_module

_STAGE = "02_network_generation"

_SYMBOL_MAP = {
    "extract_network_dataset": ("network_statistics", "extract_network_dataset"),
    "extract_thalamic_network_dataset": ("network_statistics", "extract_thalamic_network_dataset"),
    "sample_cell_location": ("spatial_layout", "sample_cell_location"),
    "REGION_POSITIONS": ("spatial_layout", "REGION_POSITIONS"),
    "LAYER_POSITIONS": ("spatial_layout", "LAYER_POSITIONS"),
}

_SUBMODULES = {
    "network_statistics",
    "spatial_layout",
    "generate_network",
    "generate_regional_network",
}


def __getattr__(name: str):
    if name in _SYMBOL_MAP:
        mod_name, attr_name = _SYMBOL_MAP[name]
        return getattr(load_stage_module(_STAGE, mod_name), attr_name)
    if name in _SUBMODULES:
        return load_stage_module(_STAGE, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "extract_network_dataset",
    "extract_thalamic_network_dataset",
    "sample_cell_location",
    "REGION_POSITIONS",
    "LAYER_POSITIONS",
    "network_statistics",
    "spatial_layout",
    "generate_network",
    "generate_regional_network",
]
