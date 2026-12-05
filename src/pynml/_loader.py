"""Lazy importlib-based loader for numbered pipeline stage directories."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Dict

from .paths import STAGE_DIRS

_MODULE_CACHE: Dict[str, ModuleType] = {}


def load_stage_module(stage_key: str, module_name: str, alias: str | None = None) -> ModuleType:
    """Load a Python module from a numbered stage directory and cache it.

    Ensures the stage directory is on ``sys.path`` so intra-stage relative/local
    imports (e.g., ``from utils import ...``) continue to resolve cleanly.
    """
    cache_key = f"{stage_key}:{module_name}"
    if cache_key in _MODULE_CACHE:
        return _MODULE_CACHE[cache_key]

    stage_dir = STAGE_DIRS[stage_key]
    module_path = stage_dir / f"{module_name}.py"
    if not module_path.exists():
        raise ImportError(f"Cannot find module {module_name!r} at {module_path}")

    stage_str = str(stage_dir)
    if stage_str not in sys.path:
        sys.path.insert(0, stage_str)

    full_name = alias or f"pynml._stages.{stage_key}.{module_name}"
    if full_name in sys.modules:
        _MODULE_CACHE[cache_key] = sys.modules[full_name]
        return sys.modules[full_name]

    spec = importlib.util.spec_from_file_location(full_name, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {module_path}")

    mod = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = mod
    spec.loader.exec_module(mod)
    _MODULE_CACHE[cache_key] = mod
    return mod
