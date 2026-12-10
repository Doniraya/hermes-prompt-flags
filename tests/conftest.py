"""Shared test loader mirroring how Hermes imports standalone plugins."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

PLUGIN_DIR = Path(__file__).resolve().parent.parent
PACKAGE_NAME = "_hermes_plugin_hermes_prompt_flags"


def load_plugin_package() -> ModuleType:
    """Load the repository root as a Python package, matching Hermes' plugin loader."""
    existing = sys.modules.get(PACKAGE_NAME)
    if existing is not None:
        return existing

    init_file = PLUGIN_DIR / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        PACKAGE_NAME,
        init_file,
        submodule_search_locations=[str(PLUGIN_DIR)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create import spec for {init_file}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE_NAME] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(PACKAGE_NAME, None)
        raise
    return module


def load_submodule(name: str) -> ModuleType:
    """Import a submodule from the loaded plugin package."""
    load_plugin_package()
    full_name = f"{PACKAGE_NAME}.{name}"
    existing = sys.modules.get(full_name)
    if existing is not None:
        return existing

    file_path = PLUGIN_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(full_name, file_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create import spec for {file_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(full_name, None)
        raise
    return module
