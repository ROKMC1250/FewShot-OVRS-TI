"""Config loading: method yaml deep-merged over base.yaml, then --set overrides.

The resolved config is written to the run directory, so the settings behind a number
stay recoverable.
"""
from __future__ import annotations

import copy
import os
import re
from datetime import datetime

import yaml

CONFIG_DIR = os.path.join("configs", "fewshot")
# YAML 1.1 only reads an exponent as a float when it has a decimal point, so "1e-2"
# would arrive as a string; cast that one shape explicitly.
_SCI = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+$")


def _parse_value(val: str):
    out = yaml.safe_load(val)
    return float(out) if isinstance(out, str) and _SCI.match(out.strip()) else out


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str, sets: list[str] | None = None) -> dict:
    """Load the method yaml over base.yaml and apply --set overrides."""
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base_name = cfg.pop("_base_", "base.yaml")
    base_path = os.path.join(os.path.dirname(path), base_name)
    if os.path.exists(base_path) and os.path.abspath(base_path) != os.path.abspath(path):
        with open(base_path) as f:
            base = yaml.safe_load(f) or {}
        cfg = _deep_merge(base, cfg)
    for kv in sets or []:
        if "=" not in kv:
            raise ValueError(f"--set expects key.path=value, got {kv!r}")
        key, val = kv.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(val)
    cfg["_config_path"] = os.path.abspath(path)
    cfg["_overrides"] = list(sets or [])
    return cfg


def save_config(cfg: dict, rundir: str, extra: dict | None = None) -> str:
    """Write the resolved config plus run metadata, keeping an existing file."""
    os.makedirs(rundir, exist_ok=True)
    path = os.path.join(rundir, "config.yaml")
    if os.path.exists(path):
        return path
    snap = copy.deepcopy(cfg)
    snap["_run"] = dict(extra or {}, saved_at=datetime.now().isoformat(timespec="seconds"))
    with open(path, "w") as f:
        yaml.safe_dump(snap, f, allow_unicode=True, sort_keys=False)
    return path


def get(cfg: dict, dotted: str, default=None):
    node = cfg
    for p in dotted.split("."):
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node
