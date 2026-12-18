"""300-key batch of the revised pipeline, both Stage-4 operating points from the same Stage 3.

Usage: python experiments/v2/batch_v2.py N        (resumable; appends to results/v2/batch.jsonl)
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from sbox12d import gen  # noqa: E402
from sbox12d.core import ALL_COMPONENTS, N_ITER, N_OUT, SELF_W, NEIGH_W  # noqa: E402
from sbox12d.metrics import analyse  # noqa: E402

OUT = os.path.join(ROOT, "results/v2/batch.jsonl")
KEYS = json.load(open(os.path.join(ROOT, "experiments/portability/keys300.json")))
SHORT = ("nl_coordinates", "nl_coord_avg", "nl_vectorial", "du", "lp", "bu")


def finish(S4a):
    rows = gen.best_output_basis(S4a)
    T = gen.apply_output_rows(S4a, rows)
    c, n_fp, note = gen.output_constant(T)
    return T ^ c, {"rows": rows, "c": c, "fixed_after_c": n_fp, "note": note,
                   "n_admissible_c": len(gen.admissible_constants(T))}


def clean(m):
    m = dict(m)
    m.pop("sac_matrix", None)
    return m


def run_key(idx):
    key = bytes.fromhex(KEYS[idx])
    t0 = time.time()
    s, x_fin = gen.run_orbit(gen.key_to_state(key), N_ITER, N_OUT, SELF_W, NEIGH_W)
    P = gen.ranking(s)
    t1 = time.time()
    S3, _, acc3, _, _ = gen.anneal(P, x_fin, gen.STAGE3, ALL_COMPONENTS)
    t2 = time.time()
    wcap, du_cap = gen.walsh_max(S3), gen.differential_uniformity(S3)
    out = {"idx": idx, "key": KEYS[idx], "P": P.tolist(), "S3": S3.tolist(),
           "P_metrics": {k: v for k, v in analyse(P, full=False).items() if k in SHORT},
           "S3_metrics": {k: v for k, v in analyse(S3, full=False).items() if k in SHORT},
           "accepted3": int(acc3), "t_orbit": round(t1 - t0, 3), "t_stage3": round(t2 - t1, 2)}
    for name, cap in (("constrained", (wcap, du_cap)), ("unconstrained", (256, 256))):
        t3 = time.time()
        S4a, _, acc4, rej4, _ = gen.anneal(S3, x_fin, gen.STAGE4, gen.STAGE4_WEIGHTS, *cap)
        t4 = time.time()
        final, info = finish(S4a)
        t5 = time.time()
        out[name] = {"S4a": S4a.tolist(), "final": final.tolist(), "accepted4": int(acc4),
                     "rejected_cap4": int(rej4), "t_stage4": round(t4 - t3, 2), "t_finish": round(t5 - t4, 3),
                     **info, "metrics": clean(analyse(final, full=True))}
    return out


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        done = {json.loads(line)["idx"] for line in open(OUT)}
    todo = [i for i in range(n) if i not in done]
    print(f"{len(todo)} keys to run ({len(done)} done)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(os.cpu_count()) as ex, open(OUT, "a") as f:
        futs = [ex.submit(run_key, i) for i in todo]
        for k, fu in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fu.result()) + "\n")
            f.flush()
            if k % 16 == 0 or k == len(todo):
                print(f"{k}/{len(todo)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
