"""Stage 05: Graph-tool dynamic, SIRS, and 3D network animations."""

from __future__ import annotations

from ._loader import load_stage_module

_STAGE = "05_network_animation"

_SYMBOL_MAP = {
    "build_network": ("network_builder", "build_network"),
    "load_network_data": ("network_utils", "load_network_data"),
    "state_to_rgba": ("network_utils", "state_to_rgba"),
    "draw_gradient_edge": ("network_utils", "draw_gradient_edge"),
}

_SUBMODULES = {
    "network_builder",
    "network_utils",
    "animate_3D",
    "animate_3D_spin",
    "dynamic_ani_general",
    "gt_SIR_ani",
    "gt_SIR_ani_ei",
    "gt_combined_ani",
    "gt_combined_ani_adv",
    "gt_dynamic",
    "gt_dynamic_adv",
    "sirs_ani_general",
    "sirs_dynamic_general",
}


def __getattr__(name: str):
    if name in _SYMBOL_MAP:
        mod_name, attr_name = _SYMBOL_MAP[name]
        return getattr(load_stage_module(_STAGE, mod_name), attr_name)
    if name in _SUBMODULES:
        return load_stage_module(_STAGE, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [*_SYMBOL_MAP.keys(), *sorted(_SUBMODULES)]
