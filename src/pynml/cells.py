"""Stage 01: Cell preparation, cataloging, clustering, and single-cell helpers."""

from __future__ import annotations

from ._loader import load_stage_module

_STAGE = "01_cell_preparation"

_SYMBOL_MAP = {
    "cluster_ct_cells": ("cluster_ct_cells", "cluster_ct_cells"),
    "cluster_it_cells": ("cluster_it_cells", "cluster_it_cells"),
    "cluster_pt_cells": ("cluster_pt_cells", "cluster_pt_cells"),
    "get_actual_segment_count": ("extract_member_segment_count", "get_actual_segment_count"),
}

_SUBMODULES = {
    "catalog_cells_by_pattern",
    "cluster_ct_cells_mod",
    "cluster_it_cells_mod",
    "cluster_pt_cells_mod",
    "extract_cell_data",
    "extract_member_segment_count",
}


def __getattr__(name: str):
    if name in _SYMBOL_MAP:
        mod_name, attr_name = _SYMBOL_MAP[name]
        return getattr(load_stage_module(_STAGE, mod_name), attr_name)
    if name in _SUBMODULES:
        mod_name = name.removesuffix("_mod")
        return load_stage_module(_STAGE, mod_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "cluster_ct_cells",
    "cluster_it_cells",
    "cluster_pt_cells",
    "get_actual_segment_count",
    "catalog_cells_by_pattern",
    "extract_cell_data",
    "extract_member_segment_count",
]
