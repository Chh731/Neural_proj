"""Stage 03: Structural network analysis and plotting."""

from __future__ import annotations

from ._loader import load_stage_module

_STAGE = "03_network_analysis"

_SUBMODULES = {
    "analysis",
    "CC",
    "FD",
    "MLP",
    "clustering",
    "conn_Ratio",
    "summary_stats",
}


def __getattr__(name: str):
    if name in _SUBMODULES:
        return load_stage_module(_STAGE, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = sorted(_SUBMODULES)
