"""Biologically symbolized 3D spatial layout (in um) for cortical and thalamic populations."""

from __future__ import annotations

import math
import random as _py_random
from typing import Dict, Optional, Tuple

# Non-overlapping cortical areal columns (x_start, width, z_start, depth) in um.
# Left/a and right/b hemispheres are symmetric across a 200 um midline gap.
REGION_POSITIONS: Dict[str, Tuple[float, float, float, float]] = {
    "S1a": (-1350.0, 400.0, 0.0, 400.0),
    "M1a": (-900.0, 400.0, 50.0, 400.0),
    "M2a": (-450.0, 350.0, 100.0, 350.0),
    "M2b": (100.0, 350.0, 100.0, 350.0),
    "M1b": (500.0, 400.0, 50.0, 400.0),
    "S1b": (950.0, 400.0, 0.0, 400.0),
}

DEFAULT_COLUMN_BOUNDS: Tuple[float, float, float, float] = (0.0, 400.0, 0.0, 400.0)

# Non-overlapping laminar cortical depths (y >= 0, pia at 1450 um) and
# subcortical thalamic nuclei (y < -150 um, below internal capsule gap).
LAYER_POSITIONS: Dict[str, Tuple[float, float]] = {
    "L1": (1285.0, 165.0),
    "L23": (900.0, 385.0),
    "L4": (700.0, 200.0),
    "L5": (350.0, 350.0),
    "L6": (0.0, 350.0),
    "TCs_core": (-350.0, 200.0),
    "TCs_matrix": (-550.0, 180.0),
    "TCs_intralaminar": (-750.0, 160.0),
}

_THALAMIC_Z_OFFSETS: Dict[str, float] = {
    "TCs_core": 0.0,
    "TCs_matrix": 120.0,
    "TCs_intralaminar": -120.0,
}

_EXCITATORY_MARKERS = ("PC", "SP", "SS", "PT", "IT", "CT", "cADpyr", "TCR")


def _is_reticular(cell_id: str) -> bool:
    return "nRT" in cell_id


def _is_excitatory(cell_id: str) -> bool:
    return any(marker in cell_id for marker in _EXCITATORY_MARKERS)


def sample_cell_location(
    cell_id: str,
    layer_id: Optional[str],
    region_id: Optional[str] = None,
    rng: Optional[_py_random.Random] = None,
) -> Tuple[float, float, float]:
    """Sample biologically symbolized (x, y, z) coordinates in um for a neuron soma.

    - Cortical layers L6->L1 are stacked without overlap from 0 to 1450 um.
    - Thalamic nuclei sit below the internal capsule (y < -150 um) and are
      separated in both depth (y) and anterior-posterior axis (z).
    - Thalamic reticular neurons (nRT*) form an outer dorsal/lateral shell
      wrapping around the corresponding TCR* relay core.
    - Cortical neurons are distributed within a cylindrical column footprint.
    """
    rgen = rng if rng is not None else _py_random

    x0, width, z0, depth = REGION_POSITIONS.get(region_id, DEFAULT_COLUMN_BOUNDS)
    y0, height = LAYER_POSITIONS.get(layer_id or "", (0.0, 100.0))

    x_center = x0 + 0.5 * width
    z_center = z0 + 0.5 * depth
    radius = 0.5 * min(width, depth)

    angle = 2.0 * math.pi * rgen.random()

    if layer_id in _THALAMIC_Z_OFFSETS:
        z_center += _THALAMIC_Z_OFFSETS[layer_id]
        if _is_reticular(cell_id):
            # Reticular shell: outer annulus (0.65R .. 1.0R) and dorsal bias
            radial = radius * math.sqrt(0.4225 + 0.5775 * rgen.random())
            y_val = y0 + (0.55 + 0.45 * rgen.random()) * height
        else:
            # Relay core: inner spheroid/cylinder (0 .. 0.75R)
            radial = radius * 0.75 * math.sqrt(rgen.random())
            y_val = y0 + (0.05 + 0.80 * rgen.random()) * height
    else:
        # Cortical column: excitatory somata slightly tighter in column core
        radial_scale = 0.85 if _is_excitatory(cell_id) else 1.0
        radial = radius * radial_scale * math.sqrt(rgen.random())

        if "_TPC_L1_" in cell_id:
            y_val = y0 + (0.35 + 0.65 * rgen.random()) * height
        elif "_TPC_L4_" in cell_id:
            y_val = y0 + (0.15 + 0.70 * rgen.random()) * height
        else:
            y_val = y0 + rgen.random() * height

    x_val = x_center + radial * math.cos(angle)
    z_val = z_center + radial * math.sin(angle)
    return round(x_val, 2), round(y_val, 2), round(z_val, 2)
