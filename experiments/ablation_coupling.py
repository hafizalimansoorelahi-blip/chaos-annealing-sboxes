"""Coupling sweep for the ablation (Fig. 4a-b): the proposed 12-node heterogeneous lattice, its 8- and 4-map versions and
a homogeneous lattice of twelve logistic maps.

For eps in (0, 1), G_i = (1 - eps) f_i + (eps / 3)(f_{i-1} + f_{i+1} + f_{i+d/2}); the paper uses eps = 0.1.
Reports, per eps and lattice, the median number of positive Lyapunov exponents, the median largest exponent and
the mean spread across nodes (0 = synchronised). Run: .venv/Scripts/python.exe experiments/ablation_coupling.py [out.json]
"""
import json
import os
import sys

import numpy as np
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sbox12d.core import CLIP_HI, CLIP_LO  # noqa: E402
from sbox12d.batch import batch_keys  # noqa: E402
from experiments.lattice_maps import dmap, fmap, gram_schmidt, key_state  # noqa: E402


@njit(cache=True)
def step_eps(x, F, xn, mids, eps):
    d = mids.shape[0]
    for i in range(d):
        F[i] = fmap(mids[i], x, i, d)
    for i in range(d):
        g = (1.0 - eps) * F[i] + (eps / 3.0) * (F[(i - 1) % d] + F[(i + 1) % d] + F[(i + d // 2) % d])
        xn[i] = min(max(g, CLIP_LO), CLIP_HI)


@njit(cache=True)
def lyap_eps(x0, mids, eps, n_transient, n_steps):
    d = mids.shape[0]
    x = x0.copy()
    xn = np.empty(d)
    F = np.empty(d)
    for _ in range(n_transient):
        step_eps(x, F, xn, mids, eps)
        x[:] = xn
    Q = np.eye(d)
    J = np.empty((d, d))
    rows = np.empty((d, d))
    logs = np.zeros(d)
    spread = 0.0
    for _ in range(n_steps):
        for i in range(d):
            dmap(mids[i], x, i, d, rows[i])
            F[i] = fmap(mids[i], x, i, d)
        for i in range(d):
            g = (1.0 - eps) * F[i] + (eps / 3.0) * (F[(i - 1) % d] + F[(i + 1) % d] + F[(i + d // 2) % d])
            clipped = g <= CLIP_LO or g >= CLIP_HI
            for k in range(d):
                J[i, k] = 0.0 if clipped else ((1.0 - eps) * rows[i, k] + (eps / 3.0) * (
                    rows[(i - 1) % d, k] + rows[(i + 1) % d, k] + rows[(i + d // 2) % d, k]))
        Z = J @ Q
        gram_schmidt(Z, Q, logs)
        step_eps(x, F, xn, mids, eps)
        x[:] = xn
        spread += np.std(x)
    return logs / n_steps, spread / n_steps


def main(n_keys=5, out_path="results/ablation_coupling.json"):
    keys = batch_keys(n_keys, seed=20261202)
    lattices = {"heterogeneous": np.arange(12), "homogeneous logistic": np.zeros(12, dtype=np.int64),
                "8D heterogeneous": np.array([0, 1, 3, 5, 7, 8, 9, 10], dtype=np.int64),
                "4D heterogeneous": np.array([0, 5, 7, 8], dtype=np.int64)}
    out = []
    for eps in [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        line = [f"eps {eps:4.2f}"]
        for name, m in lattices.items():
            les, sps = [], []
            for k in keys:
                le, sp = lyap_eps(key_state(k, len(m)), m, eps, 2500, 8000)
                les.append(le)
                sps.append(sp)
            npos = [int(np.sum(le > 1e-3)) for le in les]
            lmax = [float(le.max()) for le in les]
            out.append({"eps": eps, "lattice": name, "n_pos": npos, "lmax": lmax, "spread": [float(s) for s in sps]})
            line.append(f"{name}: pos {int(np.median(npos)):2d} lmax {np.median(lmax):.3f} spread {np.mean(sps):.3f}")
        print(" | ".join(line), flush=True)
    json.dump(out, open(out_path, "w"))


if __name__ == "__main__":
    main(out_path=sys.argv[1] if len(sys.argv) > 1 else "results/ablation_coupling.json")
