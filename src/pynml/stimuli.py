"""Stage 06: External stimuli simulation (TMS, Visual, Pain) and animation."""

from __future__ import annotations

from ._loader import load_stage_module

_STAGE = "06_stimuli_simulation"

_SYMBOL_MAP = {
    "get_tms_steady_state_rates": ("TMS_stimuli_simulation", "get_tms_steady_state_rates"),
    "get_visual_steady_state_rates": ("Visual_stimuli_simulation", "get_visual_steady_state_rates"),
    "get_pain_steady_state_rates": ("Pain_stimuli_simulation", "get_pain_steady_state_rates"),
}

_SUBMODULES = {
    "TMS_stimuli_simulation",
    "Visual_stimuli_simulation",
    "Pain_stimuli_simulation",
    "animate_stimulation_dynamics",
}


def __getattr__(name: str):
    if name in _SYMBOL_MAP:
        mod_name, attr_name = _SYMBOL_MAP[name]
        return getattr(load_stage_module(_STAGE, mod_name), attr_name)
    if name in _SUBMODULES:
        return load_stage_module(_STAGE, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [*_SYMBOL_MAP.keys(), *sorted(_SUBMODULES)]
