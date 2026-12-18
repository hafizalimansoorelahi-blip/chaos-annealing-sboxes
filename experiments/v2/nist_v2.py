"""NIST SP 800-22 on the revised (portable) lattice output: 100 sequences of 10^6 bits from
floor(2^32 s_t), SHAKE-256 key schedule. Same test code as experiments/nist.py."""
import json
import os
import sys

import numpy as np
from numba import njit

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from experiments import nist as N  # noqa: E402
from sbox12d import gen  # noqa: E402
from sbox12d.batch import batch_keys  # noqa: E402
from sbox12d.core import N_DIM, SELF_W, NEIGH_W  # noqa: E402


@njit(cache=True)
def stream_bits(x0, n_words):
    x = x0.copy()
    xn = np.empty(N_DIM)
    F = np.empty(N_DIM)
    bits = np.empty(32 * n_words, dtype=np.uint8)
    for t in range(n_words):
        gen.lattice_step(x, F, xn, SELF_W, NEIGH_W)
        x[:] = xn
        u = np.int64(gen.scalar_output(x) * 4294967296.0)
        for k in range(32):
            bits[32 * t + k] = (u >> (31 - k)) & 1
    return bits


def one(key):
    _, x = gen.run_orbit(gen.key_to_state(key), 2500, 1, SELF_W, NEIGH_W)
    e = stream_bits(x, N.N_BITS // 32)
    return {k: v for k, v in N.run_all(e).items() if v is not None}


def main(n_seq=100):
    from concurrent.futures import ProcessPoolExecutor
    keys = batch_keys(n_seq, seed=99)
    with ProcessPoolExecutor(int(os.environ.get("NPROC", 8))) as ex:
        res = list(ex.map(one, keys))
    per_test = {}
    for r in res:
        for name, ps in r.items():
            per_test.setdefault(name, []).append(ps)
    summary = {}
    for name, rows in per_test.items():
        P = np.array(rows)
        props = (P >= N.ALPHA).mean(axis=0)
        unif = []
        for col in P.T:
            h = np.histogram(col, bins=10, range=(0, 1))[0]
            exp = len(col) / 10
            unif.append(N.igamc(9 / 2, np.sum((h - exp) ** 2 / exp) / 2))
        lo = 0.99 - 3 * np.sqrt(0.99 * 0.01 / P.shape[0])
        summary[name] = {"sequences": int(P.shape[0]), "subtests": int(P.shape[1]),
                         "proportion_min": float(props.min()), "proportion_mean": float(props.mean()),
                         "subtests_below_proportion": int(np.sum(props < lo)),
                         "uniformity_p_min": float(min(unif)), "uniformity_p_median": float(np.median(unif)),
                         "subtests_below_uniformity": int(np.sum(np.array(unif) < 1e-4))}
    summary["_acceptance"] = {"min_proportion": 0.99 - 3 * np.sqrt(0.99 * 0.01 / n_seq), "min_uniformity_p": 0.0001}
    json.dump(summary, open(os.path.join(ROOT, "results/v2/nist_v2.json"), "w"), indent=1)
    for k, v in summary.items():
        print(k, v)


if __name__ == "__main__":
    main()
