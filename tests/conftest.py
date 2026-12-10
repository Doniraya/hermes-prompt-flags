"""Shared test helpers mirroring how Hermes imports standalone plugins."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from hermes_prompt_flags.models import PluginSettings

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


def make_settings(**overrides: object) -> PluginSettings:
    """Build PluginSettings with sensible test presets and caller overrides."""
    raw: dict[str, object] = {
        "enabled": True,
        "allow_model_override": True,
        "allowed_models": [],
        "presets": {
            "fast": {"model": "gemini-3.8-flash", "reasoning_effort": "low"},
            "deep": {"reasoning_effort": "xhigh", "temperature": 0.2},
            "chat": {"reasoning_effort": "low", "tools": False, "max_tokens": 1024},
        },
        "show_receipt": False,
        "locale": "en",
    }
    raw.update(overrides)
    return PluginSettings.from_config(raw.get)
