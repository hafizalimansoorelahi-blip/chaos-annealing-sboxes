"""Ablation of the chaotic source with the revised pipeline (no power map, portable arithmetic,
constrained Stage 4 as default). Same six sources and coupling rule as experiments/ablation_lattice.py;
with d = 12 and maps 0..11 the source is exactly sbox12d/gen.py (checked by `check`).

Run from the project root:
  .venv/Scripts/python.exe experiments/v2/ablation_v2.py check
  .venv/Scripts/python.exe experiments/v2/ablation_v2.py sboxes 200
"""
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from numba import njit

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from sbox12d import gen  # noqa: E402
from sbox12d.gen import sinpi, chebyshev3, exp_neg, CIRCLE_K  # noqa: E402
from sbox12d.core import (ALL_COMPONENTS, CLIP_HI, CLIP_LO, REV8, RULE30, SELF_W, NEIGH_W, SIGNS32,  # noqa: E402
                          WEIGHTS, N_ITER, N_OUT, _penalty, _top, ddt_matrix, ddt_swap, walsh_matrix)
from sbox12d.batch import batch_keys  # noqa: E402
from sbox12d.metrics import analyse  # noqa: E402

VARIANTS = {
    "12D heterogeneous (paper)": list(range(12)),
    "12D homogeneous logistic": [0] * 12,
    "8D heterogeneous": [0, 1, 3, 5, 7, 8, 9, 10],
    "4D heterogeneous": [0, 5, 7, 8],
    "1D logistic map": [0],
    "SHAKE-256 only (no chaos)": None,
}
OUT = os.path.join(ROOT, "results/v2/ablation_sboxes.jsonl")


@njit(cache=True)
def fmap(mid, x, i, d):
    v = x[i]
    if mid == 0:
        return 3.99 * v * (1.0 - v)
    if mid == 1:
        return sinpi(v) / 2.0 + 0.5
    if mid == 2:
        return min(max(2.6 * v - 2.4 * (v * v * v), 0.0), 1.0)
    if mid == 3:
        return 2.0 * v if v < 0.5 else 2.0 * (1.0 - v)
    if mid == 4:
        return chebyshev3(v)
    if mid == 5:
        return (3.7 * v) % 1.0
    if mid == 6:
        return math.sqrt(abs(sinpi(v)))
    if mid == 7:
        return (v + 0.1 - CIRCLE_K * sinpi(2.0 * v)) % 1.0
    if mid == 8:
        return RULE30[int(256.0 * v)] / 256.0
    if mid == 9:
        mu = 3.7 + 0.29 * sinpi(2.0 * x[(i + 1) % d])
        return mu * v * (1.0 - v)
    if mid == 10:
        return (0.9 / (v * v + 0.15)) % 1.0
    return REV8[int(256.0 * v)] / 256.0


@njit(cache=True)
def gstep(x, F, xn, mids):
    d = mids.shape[0]
    for i in range(d):
        F[i] = fmap(mids[i], x, i, d)
    for i in range(d):
        if d == 1:
            g = F[0]
        elif d < 4:
            g = SELF_W * F[i] + 1.5 * NEIGH_W * (F[(i - 1) % d] + F[(i + 1) % d])
        else:
            g = SELF_W * F[i] + NEIGH_W * (F[(i - 1) % d] + F[(i + 1) % d] + F[(i + d // 2) % d])
        xn[i] = min(max(g, CLIP_LO), CLIP_HI)


@njit(cache=True)
def gscalar(x):
    s = 0.0
    for i in range(x.shape[0]):
        s += WEIGHTS[i] * x[i]
    return s % 1.0


@njit(cache=True)
def gorbit(x0, mids, n_iter, n_keep):
    d = mids.shape[0]
    x = x0.copy()
    xn = np.empty(d)
    F = np.empty(d)
    s = np.empty(n_keep)
    for t in range(n_iter):
        gstep(x, F, xn, mids)
        x[:] = xn
        k = t - (n_iter - n_keep)
        if k >= 0:
            s[k] = gscalar(x)
    return s, x


def key_state(key, d):
    h = hashlib.shake_256(key).digest(8 * d)
    return np.array([((int.from_bytes(h[8 * i:8 * i + 8], "big") >> 12) + 0.5) / float(1 << 52) for i in range(d)])


@njit(cache=True)
def gsa(S_init, x_state, mids, T0, alpha, T_min, epoch, n_iters, threshold, du_weight, du_target,
        use_chaos, seed, comp_w, wcap, du_cap):
    """gen.cd_sa with the decisions taken from a generalised lattice (or a PRNG for the SHAKE source)."""
    d = mids.shape[0]
    S = S_init.copy()
    W = walsh_matrix(S).astype(np.int32)
    wmax = np.zeros(256, dtype=np.int64)
    for b in range(1, 256):
        m = 0
        for a in range(256):
            if abs(W[b, a]) > m:
                m = abs(W[b, a])
        wmax[b] = m
    D = ddt_matrix(S)
    cnt = np.zeros(257, dtype=np.int64)
    for a in range(1, 256):
        for c in range(256):
            cnt[D[a, c]] += 1
    du = _top(cnt, 256)
    nl_cost = 0
    for b in range(1, 256):
        nl_cost += comp_w[b] * _penalty(wmax[b], threshold, False)
    cost = nl_cost + du_weight * (du - du_target) ** 2
    best_S = S.copy()
    best_cost = cost
    x = x_state.copy()
    xn = np.empty(d)
    F = np.empty(d)
    newmax = np.empty(256, dtype=np.int64)
    ub = np.empty(256, dtype=np.int32)
    va = np.empty(256, dtype=np.int32)
    if not use_chaos:
        np.random.seed(seed)
    T = T0
    for it in range(n_iters):
        if it > 0 and it % epoch == 0:
            T = max(T_min, alpha * T)
        if use_chaos:
            gstep(x, F, xn, mids)
            x[:] = xn
            U = np.int64(gscalar(x) * 1099511627776.0)
            i = U & 255
            j = (U >> 8) & 255
            r = ((U >> 16) & 0xFFFFFF) / 16777216.0
        else:
            i = np.random.randint(0, 256)
            j = np.random.randint(0, 256)
            r = np.random.random()
        if i == j:
            continue
        si = S[i]
        sj = S[j]
        for a in range(256):
            va[a] = SIGNS32[a, i] - SIGNS32[a, j]
        d_nl = 0
        mall = 0
        for b in range(1, 256):
            u = SIGNS32[b, sj] - SIGNS32[b, si]
            ub[b] = u
            if u == 0 or comp_w[b] == 0:
                newmax[b] = wmax[b]
            else:
                m = np.int32(0)
                for a in range(256):
                    val = np.int32(abs(W[b, a] + u * va[a]))
                    if val > m:
                        m = val
                newmax[b] = m
                d_nl += comp_w[b] * (_penalty(m, threshold, False) - _penalty(wmax[b], threshold, False))
            if newmax[b] > mall:
                mall = newmax[b]
        if mall > wcap:
            continue
        ddt_swap(D, cnt, S, i, j)
        new_du = _top(cnt, du + 4)
        if new_du > du_cap:
            ddt_swap(D, cnt, S, i, j)
            continue
        d_cost = d_nl + du_weight * ((new_du - du_target) ** 2 - (du - du_target) ** 2)
        if d_cost <= 0 or r < exp_neg(-d_cost / T):
            for b in range(1, 256):
                u = ub[b]
                if u != 0:
                    for a in range(256):
                        W[b, a] += u * va[a]
                wmax[b] = newmax[b]
            du = new_du
            cost += d_cost
            if cost < best_cost:
                best_cost = cost
                best_S[:] = S
        else:
            ddt_swap(D, cnt, S, i, j)
    return best_S


def run_sa(S, x, m, cfg, chaos, seed, comp_w, wcap=256, du_cap=256):
    return gsa(np.asarray(S, np.int64), x, m, cfg["T0"], cfg["alpha"], cfg["T_min"], cfg["epoch"],
               cfg["n_iters"], cfg["threshold"], cfg["du_weight"], cfg["du_target"], chaos, seed, comp_w,
               wcap, du_cap)


def pipeline(key, name):
    """Returns (P, Stage-3 S-box, final S-box, timings) for one key and one source."""
    mids = VARIANTS[name]
    t0 = time.time()
    if mids is None:
        h = hashlib.shake_256(b"ablation-shake" + key).digest(8 * 256 + 8)
        s = np.array([int.from_bytes(h[8 * k:8 * k + 8], "big") / 2.0 ** 64 for k in range(256)])
        seed = int.from_bytes(h[-8:], "big") % (2 ** 32)
        x = np.zeros(1)
        m = np.zeros(1, dtype=np.int64)
        chaos = False
    else:
        m = np.array(mids, dtype=np.int64)
        s, x = gorbit(key_state(key, len(m)), m, N_ITER, N_OUT)
        seed = 0
        chaos = True
    P = gen.ranking(s)
    t1 = time.time()
    S3 = run_sa(P, x, m, gen.STAGE3, chaos, seed, ALL_COMPONENTS)
    t2 = time.time()
    S4 = run_sa(S3, x, m, gen.STAGE4, chaos, seed, gen.STAGE4_WEIGHTS, gen.walsh_max(S3),
                gen.differential_uniformity(S3))
    t3 = time.time()
    rows = gen.best_output_basis(S4)
    T = gen.apply_output_rows(S4, rows)
    c, _, _ = gen.output_constant(T)
    return P, S3, T ^ c, (t1 - t0, t2 - t1, t3 - t2, time.time() - t3)


def check():
    keys = json.load(open(os.path.join(ROOT, "experiments/portability/keys300.json")))
    key = bytes.fromhex(keys[0])
    s1, x1 = gen.run_orbit(gen.key_to_state(key), N_ITER, N_OUT, SELF_W, NEIGH_W)
    s2, x2 = gorbit(key_state(key, 12), np.arange(12, dtype=np.int64), N_ITER, N_OUT)
    print("orbit identical:", np.array_equal(s1, s2), np.array_equal(x1, x2))
    _, _, final, _ = pipeline(key, "12D heterogeneous (paper)")
    print("final S-box identical to sbox12d/gen.py:", np.array_equal(final, gen.pipeline(key)))


def sbox_task(args):
    name, key_hex = args
    P, S3, S, tm = pipeline(bytes.fromhex(key_hex), name)
    a3 = analyse(S3, full=False)
    a = analyse(S)
    keep = ("nl_vectorial", "nl_coord_avg", "nl_coord_min", "nl_coordinates", "du", "lp", "bu", "fixed_points",
            "bijective", "sac_mean", "bic_nl_min", "transparency_order")
    return {"variant": name, "key": key_hex, "t_orbit": tm[0], "t_stage3": tm[1], "t_stage4": tm[2],
            "t_finish": tm[3], "sbox": S.tolist(),
            "stage3": {k: a3[k] for k in ("nl_vectorial", "du", "nl_coord_avg", "lp")}, **{k: a[k] for k in keep}}


def sboxes(n_keys=200):
    keys = [k.hex() for k in batch_keys(n_keys, seed=20261202)]   # first 50 = the keys of the v1 ablation
    tasks = [(name, k) for k in keys for name in VARIANTS]
    done = set()
    if os.path.exists(OUT):
        done = {(r["variant"], r["key"]) for r in map(json.loads, open(OUT))}
    tasks = [t for t in tasks if t not in done]
    print(len(tasks), "tasks", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex, open(OUT, "a") as f:
        futs = [ex.submit(sbox_task, t) for t in tasks]
        for n, fu in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fu.result()) + "\n")
            f.flush()
            if n % 48 == 0 or n == len(tasks):
                print(f"{n}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        check()
    elif cmd == "sboxes":
        sboxes(int(sys.argv[2]) if len(sys.argv) > 2 else 200)
