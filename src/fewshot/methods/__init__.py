"""Method registry. Imports are deferred so a process only loads the method it runs."""
from __future__ import annotations

REGISTRY = {
    "zero_shot": "zero_shot:ZeroShot",
    "ti": "ti:TextualInversion",
}

_CFG_SECTION = {"ti": "train"}


def build_method(name, cfg=None):
    if name not in REGISTRY:
        raise KeyError(f"unknown method '{name}'. options: {sorted(REGISTRY)}")
    mod_name, cls_name = REGISTRY[name].split(":")
    import importlib
    mod = importlib.import_module(f"src.fewshot.methods.{mod_name}")
    sec = _CFG_SECTION.get(name)
    kwargs = dict(cfg.get(sec) or {}) if (cfg and sec) else {}
    return getattr(mod, cls_name)(**kwargs)
