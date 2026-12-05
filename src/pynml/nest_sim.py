"""Stage 07: NEST spiking network simulations, NNMT mean-field, and result readers."""

from __future__ import annotations

from ._loader import load_stage_module

_STAGE = "07_nest_simulation"

_SUBMODULES = {
    "nest_simulation",
    "nest_yaml_simulation",
    "nest_batch_simulations",
    "nest_batch_simulations_improved",
    "nest_optimization",
    "nnmt_MF",
    "read_results",
    "read_spiketimes",
}


def __getattr__(name: str):
    if name in _SUBMODULES:
        return load_stage_module(_STAGE, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = sorted(_SUBMODULES)
