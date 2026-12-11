"""YAML config loading with single-level inheritance (`base: other.yaml`)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config. A top-level `base:` key (path relative to the file) is
    loaded first and the current file is deep-merged on top of it."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    base_ref = cfg.pop("base", None)
    if base_ref:
        base_cfg = load_config(path.parent / base_ref)
        cfg = _deep_merge(base_cfg, cfg)
    return cfg


# Keys that only affect speed / resources, never the experiment itself. Overrides
# are limited to these so a command-line flag cannot silently change a run.
RUNTIME_KEYS = {
    "training.num_workers",
    "training.eval_loader_workers",
    "training.metric_workers",
    "training.memory_cap_gb",
}


def apply_overrides(cfg: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply `section.key=value` overrides (value parsed as YAML) for RUNTIME_KEYS."""
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        key, _, raw = item.partition("=")
        if key not in RUNTIME_KEYS:
            raise ValueError(f"override {key!r} not allowed; allowed: {sorted(RUNTIME_KEYS)}")
        section, name = key.split(".", 1)
        cfg[section][name] = yaml.safe_load(raw)
    return cfg
