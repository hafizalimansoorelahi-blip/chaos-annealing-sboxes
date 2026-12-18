"""Parallel runner: one task = (key, pipeline config) -> S-box + summary metrics."""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .core import generate_sbox
from .metrics import analyse

BATCH_SEED = 20261103


def batch_keys(n, seed=BATCH_SEED):
    """Reproducible 512-bit test keys."""
    rng = np.random.default_rng(seed)
    return [rng.bytes(64) for _ in range(n)]


def run_task(task):
    key_hex, cfg = task
    cfg = dict(cfg)
    full = cfg.pop("full_metrics", False)
    tag = cfg.pop("tag", {})
    if "prng_start_seed" in cfg:                 # ablation: start from a PRNG permutation
        cfg["start"] = np.random.default_rng(cfg.pop("prng_start_seed")).permutation(256)
    t = time.time()
    S, info = generate_sbox(bytes.fromhex(key_hex), **cfg)
    m = analyse(S, full=full)
    m.pop("sac_matrix", None)
    out = dict(tag)
    out.update({"key": key_hex, "sbox": S.tolist(), "seconds": round(time.time() - t, 2)})
    out.update({k: v for k, v in m.items() if k != "diff_spectrum"})
    out["diff_spectrum"] = m["diff_spectrum"]
    if "cost" in info:
        out.update(cost=info["cost"], accepted=info["accepted"])
    return out


def run_batch(tasks, out_path, workers=None):
    workers = workers or os.cpu_count()
    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(run_task, tasks, chunksize=1):
            results.append(r)
    with open(out_path, "w") as f:
        json.dump(results, f)
    return results
