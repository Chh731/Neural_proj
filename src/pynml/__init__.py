"""PyNML structured neural network modeling pipeline.

Stage packages:
    pynml.paths       - Centralized paths and stage-output discovery helpers
    pynml.cells       - Stage 01: Cell preparation, cataloging, and clustering
    pynml.network     - Stage 02: NeuroML network generation and statistics
    pynml.analysis    - Stage 03: Structural network analysis and plotting
    pynml.extraction  - Stage 04: Graph-tool building, param extraction, MF YAML
    pynml.animation   - Stage 05: Graph-tool dynamic / SIRS / 3D animations
    pynml.stimuli     - Stage 06: External stimuli simulation (TMS, Visual, Pain)
    pynml.nest_sim    - Stage 07: NEST spiking network simulations and readers
    pynml.pynn_mf     - Stage 08: PyNN mean-field simulation and optimization
"""

from . import paths

__all__ = [
    "paths",
    "cells",
    "network",
    "analysis",
    "extraction",
    "animation",
    "stimuli",
    "nest_sim",
    "pynn_mf",
]
