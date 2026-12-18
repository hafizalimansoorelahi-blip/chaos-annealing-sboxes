"""Generator-level security of the orbit sources: key collisions, cycles and weak keys (E1, E2).

Pre-registered in results/v2/weak_keys_PREREG.md (hypotheses, metrics and thresholds fixed before the runs).
The maps are the portable maps of the revised generator (experiments/v2/ablation_v2.py); the coupling is
G_i = (1 - eps) f_i + (eps / 3)(f_{i-1} + f_{i+1} + f_{i+d/2}), which at eps = 0.1 is the generator of the paper.

Run from the project root:
  .venv/Scripts/python.exe experiments/v2/weak_keys.py check        # bit-exact agreement with the generator
  .venv/Scripts/python.exe experiments/v2/weak_keys.py e1           # key collisions and cycles over the eps grid
  .venv/Scripts/python.exe experiments/v2/weak_keys.py e2           # cycles up to 10^7 steps at eps = 0.1
  .venv/Scripts/python.exe experiments/v2/weak_keys.py confirm      # full generator for weak keys of failing cells
  .venv/Scripts/python.exe experiments/v2/weak_keys.py summary
"""
import hashlib
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from experiments.v2.ablation_v2 import VARIANTS, fmap, gorbit, gscalar, key_state, pipeline  # noqa: E402
from experiments.lattice_maps import dmap, gram_schmidt  # noqa: E402
from sbox12d import gen  # noqa: E402
from sbox12d.batch import batch_keys  # noqa: E402
from sbox12d.core import (ALL_COMPONENTS, CLIP_HI, CLIP_LO, N_ITER, N_OUT, SIGNS32, _penalty, _top,  # noqa: E402
                          ddt_matrix, ddt_swap, walsh_matrix)
from sbox12d.gen import exp_neg  # noqa: E402
from sbox12d.metrics import analyse  # noqa: E402

SOURCES = {k: v for k, v in VARIANTS.items() if v is not None}
PAPER = "12D heterogeneous (paper)"
ONE_D = "1D logistic map"
EPS = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
N_KEYS = 1000
KEY_SEED = 20261208
HORIZON = 1_000_000            # stream steps consumed by Stage 3 and Stage 4
E2_TOTAL = 10_000_000
N_LYAP = 100
OUT_DIR = os.path.join(ROOT, "results/v2")
NPROC = int(os.environ.get("NPROC", os.cpu_count()))


@njit(cache=True)
def step_eps(x, F, xn, mids, eps):
    d = mids.shape[0]
    for i in range(d):
        F[i] = fmap(mids[i], x, i, d)
    for i in range(d):
        if d == 1:
            g = F[0]
        else:
            g = (1.0 - eps) * F[i] + (eps / 3.0) * (F[(i - 1) % d] + F[(i + 1) % d] + F[(i + d // 2) % d])
        xn[i] = min(max(g, CLIP_LO), CLIP_HI)


@njit(cache=True)
def run_key(x0, mids, eps, n_iter, n_keep, horizon):
    """Ranked samples, 64-bit hash of the stream U_1..U_horizon, and Brent's cycle detection on the exact state
    over all n_iter + horizon steps: (samples, hash, cycle length or 0, step at which it was detected)."""
    d = mids.shape[0]
    x = x0.copy()
    xn = np.empty(d)
    F = np.empty(d)
    s = np.empty(n_keep)
    tort = x0.copy()
    power = 1
    lam = 1
    cyc_len = 0
    cyc_at = -1
    h = np.uint64(0xCBF29CE484222325)
    mul = np.uint64(0x9E3779B97F4A7C15)
    sh = np.uint64(29)
    for t in range(n_iter + horizon):
        step_eps(x, F, xn, mids, eps)
        x[:] = xn
        if n_iter - n_keep <= t < n_iter:
            s[t - (n_iter - n_keep)] = gscalar(x)
        if t >= n_iter:
            u = np.uint64(np.int64(gscalar(x) * 1099511627776.0))
            h = (h ^ u) * mul
            h = h ^ (h >> sh)
        if cyc_len == 0:
            same = True
            for i in range(d):
                if tort[i] != x[i]:
                    same = False
                    break
            if same:
                cyc_len = lam
                cyc_at = t + 1
            else:
                if power == lam:
                    tort[:] = x
                    power *= 2
                    lam = 0
                lam += 1
    return s, h, cyc_len, cyc_at


@njit(cache=True)
def brent_only(x0, mids, eps, total):
    """(cycle length, step of detection) of the exact binary64 state within `total` steps, or (0, -1)."""
    d = mids.shape[0]
    x = x0.copy()
    xn = np.empty(d)
    F = np.empty(d)
    tort = x0.copy()
    power = 1
    lam = 1
    for t in range(total):
        step_eps(x, F, xn, mids, eps)
        x[:] = xn
        same = True
        for i in range(d):
            if tort[i] != x[i]:
                same = False
                break
        if same:
            return lam, t + 1
        if power == lam:
            tort[:] = x
            power *= 2
            lam = 0
        lam += 1
    return 0, -1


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
    for _ in range(n_steps):
        for i in range(d):
            dmap(mids[i], x, i, d, rows[i])
            F[i] = fmap(mids[i], x, i, d)
        for i in range(d):
            if d == 1:
                g = F[0]
            else:
                g = (1.0 - eps) * F[i] + (eps / 3.0) * (F[(i - 1) % d] + F[(i + 1) % d] + F[(i + d // 2) % d])
            clipped = g <= CLIP_LO or g >= CLIP_HI
            for k in range(d):
                if clipped:
                    J[i, k] = 0.0
                elif d == 1:
                    J[i, k] = rows[0, k]
                else:
                    J[i, k] = (1.0 - eps) * rows[i, k] + (eps / 3.0) * (
                        rows[(i - 1) % d, k] + rows[(i + 1) % d, k] + rows[(i + d // 2) % d, k])
        Z = J @ Q
        gram_schmidt(Z, Q, logs)
        step_eps(x, F, xn, mids, eps)
        x[:] = xn
    return logs / n_steps


def keys():
    return batch_keys(N_KEYS, seed=KEY_SEED)


# ------------------------------------------------------------------------------------------------- E1 ----

def e1_task(args):
    name, eps, idxs = args
    m = np.array(SOURCES[name], dtype=np.int64)
    ks = keys()
    out = []
    for k in idxs:
        s, h, cl, ca = run_key(key_state(ks[k], len(m)), m, eps, N_ITER, N_OUT, HORIZON)
        P = gen.ranking(s)
        rec = {"source": name, "eps": eps, "key": k, "p_hash": hashlib.sha256(P.tobytes()).hexdigest()[:16],
               "stream_hash": f"{int(h):016x}", "cycle_len": int(cl), "cycle_at": int(ca),
               "p_ties": int(N_OUT - len(np.unique(s)))}
        if k < N_LYAP:
            le = lyap_eps(key_state(ks[k], len(m)), m, eps, 2500, 8000)
            rec["lmax"] = float(le.max())
            rec["n_pos"] = int(np.sum(le > 1e-3))
        out.append(rec)
    return out


def cells():
    for name in SOURCES:
        for eps in ([0.1] if name == ONE_D else EPS):
            yield name, eps


def e1():
    path = os.path.join(OUT_DIR, "weak_keys_e1.jsonl")
    done = set()
    if os.path.exists(path):
        for r in map(json.loads, open(path)):
            done.add((r["source"], r["eps"], r["key"]))
    chunk = 50
    tasks = []
    for name, eps in cells():
        todo = [k for k in range(N_KEYS) if (name, eps, k) not in done]
        tasks += [(name, eps, todo[i:i + chunk]) for i in range(0, len(todo), chunk)]
    print(len(tasks), "tasks", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=NPROC) as ex, open(path, "a") as f:
        for n, res in enumerate(ex.map(e1_task, tasks), 1):
            for r in res:
                f.write(json.dumps(r) + "\n")
            f.flush()
            if n % 20 == 0 or n == len(tasks):
                print(f"{n}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------- E2 ----

def e2_task(args):
    name, idxs = args
    m = np.array(SOURCES[name], dtype=np.int64)
    ks = keys()
    out = []
    for k in idxs:
        cl, ca = brent_only(key_state(ks[k], len(m)), m, 0.1, E2_TOTAL)
        out.append({"source": name, "key": k, "cycle_len": int(cl), "cycle_at": int(ca)})
    return out


def e2():
    path = os.path.join(OUT_DIR, "weak_keys_e2.jsonl")
    done = set()
    if os.path.exists(path):
        done = {(r["source"], r["key"]) for r in map(json.loads, open(path))}
    tasks = []
    for name in SOURCES:
        todo = [k for k in range(N_KEYS) if (name, k) not in done]
        tasks += [(name, todo[i:i + 25]) for i in range(0, len(todo), 25)]
    print(len(tasks), "tasks", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=NPROC) as ex, open(path, "a") as f:
        for n, res in enumerate(ex.map(e2_task, tasks), 1):
            for r in res:
                f.write(json.dumps(r) + "\n")
            f.flush()
            if n % 20 == 0 or n == len(tasks):
                print(f"{n}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------- summary ----

def summarize_e1():
    rows = [json.loads(line) for line in open(os.path.join(OUT_DIR, "weak_keys_e1.jsonl"))]
    by = {}
    for r in rows:
        by.setdefault((r["source"], r["eps"]), []).append(r)
    out = []
    for (name, eps), rr in sorted(by.items(), key=lambda kv: (list(SOURCES).index(kv[0][0]), kv[0][1])):
        rr = sorted(rr, key=lambda r: r["key"])
        pair = Counter((r["p_hash"], r["stream_hash"]) for r in rr)
        colliding = [r["key"] for r in rr if pair[(r["p_hash"], r["stream_hash"])] > 1]
        cycling = [r["key"] for r in rr if r["cycle_len"] > 0]
        weak = sorted(set(colliding) | set(cycling))
        lm = [r["lmax"] for r in rr if "lmax" in r]
        cl = [r["cycle_len"] for r in rr if r["cycle_len"] > 0]
        out.append({"source": name, "eps": eps, "keys": len(rr),
                    "distinct_pairs": len(pair), "distinct_P": len({r["p_hash"] for r in rr}),
                    "distinct_streams": len({r["stream_hash"] for r in rr}),
                    "colliding": len(colliding), "cycling": len(cycling), "weak": len(weak),
                    "weak_keys_first": weak[:8],
                    "cycle_len_min": min(cl) if cl else None, "cycle_len_max": max(cl) if cl else None,
                    "cycle_lengths_distinct": sorted(set(cl))[:10],
                    "cycle_at_max": max((r["cycle_at"] for r in rr if r["cycle_len"] > 0), default=None),
                    "p_ties_max": max(r["p_ties"] for r in rr),
                    "lmax_median": float(np.median(lm)) if lm else None,
                    "lmax_min": float(np.min(lm)) if lm else None,
                    "lmax_nonpos": int(sum(v <= 1e-3 for v in lm))})
    return out


def summarize_e2():
    path = os.path.join(OUT_DIR, "weak_keys_e2.jsonl")
    if not os.path.exists(path):
        return []
    rows = [json.loads(line) for line in open(path)]
    out = []
    for name in SOURCES:
        rr = [r for r in rows if r["source"] == name]
        cyc = [r for r in rr if r["cycle_len"] > 0]
        out.append({"source": name, "keys": len(rr), "cycle_within_1e7": len(cyc),
                    "cycle_within_horizon": sum(r["cycle_at"] <= N_ITER + HORIZON for r in cyc),
                    "cycle_lengths": sorted(r["cycle_len"] for r in cyc)[:20],
                    "detected_at": sorted(r["cycle_at"] for r in cyc)[:20]})
    return out


def summary():
    res = {"prereg": "results/v2/weak_keys_PREREG.md", "keys": N_KEYS, "key_seed": KEY_SEED, "horizon": HORIZON,
           "e1": summarize_e1(), "e2": summarize_e2()}
    conf = os.path.join(OUT_DIR, "weak_keys_confirm.json")
    if os.path.exists(conf):
        res["confirm"] = json.load(open(conf))
    json.dump(res, open(os.path.join(OUT_DIR, "weak_keys.json"), "w"), indent=1)
    print(f"{'source':28s} {'eps':>5s} {'pairs':>6s} {'P':>6s} {'coll':>5s} {'cyc':>5s} {'weak':>5s} "
          f"{'cyclen':>14s} {'lmax med':>9s} {'lmax<=0':>7s}")
    for c in res["e1"]:
        cl = "" if c["cycle_len_min"] is None else f"{c['cycle_len_min']}-{c['cycle_len_max']}"
        print(f"{c['source']:28s} {c['eps']:5.2f} {c['distinct_pairs']:6d} {c['distinct_P']:6d} {c['colliding']:5d} "
              f"{c['cycling']:5d} {c['weak']:5d} {cl:>14s} {c['lmax_median']:9.3f} {c['lmax_nonpos']:7d}")
    for c in res["e2"]:
        print("E2", c)


# --------------------------------------------------------------------------------------- confirmation ----

@njit(cache=True)
def gsa_eps(S_init, x_state, mids, eps, T0, alpha, T_min, epoch, n_iters, threshold, du_weight, du_target,
            comp_w, wcap, du_cap):
    """ablation_v2.gsa (chaos branch) with the coupling strength as a parameter."""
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
    T = T0
    for it in range(n_iters):
        if it > 0 and it % epoch == 0:
            T = max(T_min, alpha * T)
        step_eps(x, F, xn, mids, eps)
        x[:] = xn
        U = np.int64(gscalar(x) * 1099511627776.0)
        i = U & 255
        j = (U >> 8) & 255
        r = ((U >> 16) & 0xFFFFFF) / 16777216.0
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
                mm = np.int32(0)
                for a in range(256):
                    val = np.int32(abs(W[b, a] + u * va[a]))
                    if val > mm:
                        mm = val
                newmax[b] = mm
                d_nl += comp_w[b] * (_penalty(mm, threshold, False) - _penalty(wmax[b], threshold, False))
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


@njit(cache=True)
def orbit_eps(x0, mids, eps, n_iter, n_keep):
    d = mids.shape[0]
    x = x0.copy()
    xn = np.empty(d)
    F = np.empty(d)
    s = np.empty(n_keep)
    for t in range(n_iter):
        step_eps(x, F, xn, mids, eps)
        x[:] = xn
        k = t - (n_iter - n_keep)
        if k >= 0:
            s[k] = gscalar(x)
    return s, x


def full_generator(key, name, eps):
    m = np.array(SOURCES[name], dtype=np.int64)
    s, x = orbit_eps(key_state(key, len(m)), m, eps, N_ITER, N_OUT)
    P = gen.ranking(s)

    def sa(S, cfg, comp_w, wcap=256, du_cap=256):
        return gsa_eps(np.asarray(S, np.int64), x, m, eps, cfg["T0"], cfg["alpha"], cfg["T_min"], cfg["epoch"],
                       cfg["n_iters"], cfg["threshold"], cfg["du_weight"], cfg["du_target"], comp_w, wcap, du_cap)
    S3 = sa(P, gen.STAGE3, ALL_COMPONENTS)
    S4 = sa(S3, gen.STAGE4, gen.STAGE4_WEIGHTS, gen.walsh_max(S3), gen.differential_uniformity(S3))
    rows = gen.best_output_basis(S4)
    T = gen.apply_output_rows(S4, rows)
    c, _, _ = gen.output_constant(T)
    return T ^ c


def confirm_task(args):
    name, eps, k = args
    S = full_generator(keys()[k], name, eps)
    a = analyse(S, full=False)
    return {"source": name, "eps": eps, "key": k, "sbox_hash": hashlib.sha256(S.tobytes()).hexdigest()[:16],
            "du": int(a["du"]), "nl_vectorial": int(a["nl_vectorial"]), "nl_coord_avg": float(a["nl_coord_avg"])}


def confirm():
    failing = [c for c in summarize_e1() if c["weak"] > 0]
    tasks = []
    for c in failing:
        for k in c["weak_keys_first"]:
            tasks.append((c["source"], c["eps"], k))
            if c["source"] != PAPER:
                tasks.append((PAPER, c["eps"], k))
    tasks = sorted(set(tasks))
    print(len(tasks), "generator runs", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=NPROC) as ex:
        res = list(ex.map(confirm_task, tasks))
    print(f"{time.time() - t0:.0f}s", flush=True)
    out = []
    for c in failing:
        for name in ([c["source"]] + ([PAPER] if c["source"] != PAPER else [])):
            rr = [r for r in res if r["source"] == name and r["eps"] == c["eps"] and r["key"] in c["weak_keys_first"]]
            out.append({"cell": [c["source"], c["eps"]], "run_with": name, "keys": [r["key"] for r in rr],
                        "distinct_sboxes": len({r["sbox_hash"] for r in rr}),
                        "du": [r["du"] for r in rr], "nl_vectorial": [r["nl_vectorial"] for r in rr],
                        "nl_coord_avg": [r["nl_coord_avg"] for r in rr]})
    json.dump(out, open(os.path.join(OUT_DIR, "weak_keys_confirm.json"), "w"), indent=1)
    for o in out:
        print(o)


# ------------------------------------------------------------------------------------------------ check ----

def check():
    k = keys()[0]
    for name, mids in SOURCES.items():
        m = np.array(mids, dtype=np.int64)
        s1, x1 = gorbit(key_state(k, len(m)), m, N_ITER, N_OUT)
        s2, x2 = orbit_eps(key_state(k, len(m)), m, 0.1, N_ITER, N_OUT)
        s3, _, _, _ = run_key(key_state(k, len(m)), m, 0.1, N_ITER, N_OUT, 10)
        print(f"{name:28s} orbit identical at eps=0.1: {np.array_equal(s1, s2) and np.array_equal(x1, x2)}, "
              f"run_key samples identical: {np.array_equal(s1, s3)}")
    # the full generator at eps = 0.1 must equal the ablation pipeline (and, for 12D, the paper's generator)
    t0 = time.time()
    S = full_generator(k, PAPER, 0.1)
    print("full generator = ablation pipeline:", np.array_equal(S, pipeline(k, PAPER)[2]),
          "= sbox12d.gen.pipeline:", np.array_equal(S, gen.pipeline(k)), f"({time.time() - t0:.0f}s)")
    # Brent on a map with a known cycle: the 4D lattice frozen by eps = 0 is not useful; use a fixed point instead
    m = np.array([3], dtype=np.int64)   # tent map: binary64 orbits reach 0 (clipped to 1e-9) quickly
    print("tent map cycle (len, step):", brent_only(np.array([0.3]), m, 0.1, 10_000))


if __name__ == "__main__":
    {"check": check, "e1": e1, "e2": e2, "confirm": confirm, "summary": summary}[sys.argv[1]]()
