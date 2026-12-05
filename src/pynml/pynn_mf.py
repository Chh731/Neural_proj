"""Stage 08: PyNN mean-field simulation, optimization, and comparison plotting."""

from __future__ import annotations

from ._loader import load_stage_module

_STAGE = "08_pynn_mean_field"

_SUBMODULES = {
    "pynn_MF",
    "MF_optimization",
    "pynn_plot",
}


def __getattr__(name: str):
    if name in _SUBMODULES:
        return load_stage_module(_STAGE, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = sorted(_SUBMODULES)
