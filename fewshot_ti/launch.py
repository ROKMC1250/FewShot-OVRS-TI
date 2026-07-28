"""Multi-GPU sharding for train.py and evaluate.py.

Each worker is a subprocess pinned to one GPU, so a shard only ever sees a single
device and no distributed setup is needed. PYTHONPATH, including the mmcv shim, is set
here rather than by the caller.
"""
from __future__ import annotations

import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SHIM = os.path.join(ROOT, "fewshot_ti", "mmseg_shim")
VENV_PY = os.path.join(ROOT, ".venv", "bin", "python")
PYTHON = VENV_PY if os.path.exists(VENV_PY) else sys.executable


def parse_gpus(spec) -> list[int]:
    """"0,1,2" or "0 1 2" -> [0, 1, 2]."""
    if isinstance(spec, (list, tuple)):
        return [int(g) for g in spec]
    return [int(g) for g in str(spec).replace(",", " ").split()]


def shard_ranges(n, k) -> list[tuple[int, int]]:
    """Contiguous [start, end) ranges covering n items over at most k shards."""
    step = (n + k - 1) // k
    out = []
    for i in range(k):
        s, e = i * step, min((i + 1) * step, n)
        if s < e:
            out.append((s, e))
    return out


def env_for(gpu) -> dict:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONPATH"] = os.pathsep.join([SHIM, ROOT] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


def run_parallel(jobs, what="job") -> None:
    """Run (gpu, argv, log_path, label) jobs concurrently, one per GPU.

    Output goes to the log files so a many-GPU run stays readable; the tail of a failing
    log is echoed before raising.
    """
    procs = []
    for gpu, argv, log_path, label in jobs:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        print(f"  [gpu {gpu}] {label}  -> {os.path.relpath(log_path, ROOT)}", flush=True)
        fh = open(log_path, "w")
        procs.append((subprocess.Popen([PYTHON, *argv], cwd=ROOT, env=env_for(gpu),
                                       stdout=fh, stderr=subprocess.STDOUT), fh, log_path, label))
    failed = []
    for p, fh, log_path, label in procs:
        rc = p.wait()
        fh.close()
        if rc != 0:
            failed.append((label, log_path))
    for label, log_path in failed:
        print(f"\n[launch] {what} failed: {label}  ({log_path})", file=sys.stderr)
        with open(log_path) as fh:
            print("".join(fh.readlines()[-15:]), file=sys.stderr)
    if failed:
        raise SystemExit(f"[launch] {len(failed)}/{len(procs)} {what}s failed")
