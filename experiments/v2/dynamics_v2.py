"""Dynamics checks (revised generator, portable maps).

  nonsmooth : how often orbits come close to the points where a map is not differentiable
  precision : Lyapunov spectrum (Jacobian QR) with the state in binary32, binary64 and 50 digits
  params    : largest exponent and number of positive exponents when each map parameter is changed
              by -5%, -1%, +1%, +5%
  periods   : eventual periods of the orbit with the state rounded to binary32 and in binary64
Usage: python experiments/v2/dynamics_v2.py nonsmooth|precision|params|periods|all
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal, getcontext

import numpy as np
from numba import njit

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from sbox12d import gen, pmath  # noqa: E402
from sbox12d.core import CLIP_HI, CLIP_LO, SELF_W, NEIGH_W, N_DIM, REV8, RULE30  # noqa: E402

OUT = os.path.join(ROOT, "results/v2/dynamics_v2.json")
KEYS = json.load(open(os.path.join(ROOT, "experiments/portability/keys300.json")))
NPROC = int(os.environ.get("NPROC", 8))


def _bisect(f, lo, hi):
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if (f(lo) > 0) == (f(mid) > 0):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


R3 = _bisect(lambda x: 2.6 * x - 2.4 * x ** 3 - 1.0, 0.6, 0.8)             # second clip point of f3
X8 = _bisect(lambda x: x + 0.1 - pmath.CIRCLE_K * math.sin(2 * math.pi * x) - 1.0, 0.5, 1.0)
KINKS = {2: [0.5, R3], 3: [0.5], 5: [1 / 3.7, 2 / 3.7, 3 / 3.7], 6: [0.0, 1.0], 7: [X8],
         10: [math.sqrt(0.9 / k - 0.15) for k in range(1, 6)]}
KINK_TAB = np.full((12, 5), np.nan)
for i, v in KINKS.items():
    KINK_TAB[i, :len(v)] = v


# ------------------------------------------------------------------------------------ nonsmooth
@njit(cache=True)
def nonsmooth_counts(x0, n_transient, n_steps, kink_tab, deltas):
    x = x0.copy()
    xn = np.empty(N_DIM)
    F = np.empty(N_DIM)
    for _ in range(n_transient):
        gen.lattice_step(x, F, xn, SELF_W, NEIGH_W)
        x[:] = xn
    near = np.zeros((N_DIM, deltas.shape[0]), dtype=np.int64)
    mind = np.full(N_DIM, 1.0)
    f3_flat = 0
    lattice_clip = 0
    for _ in range(n_steps):
        for i in range(N_DIM):
            v = x[i]
            d = 1.0
            if i == 8 or i == 11:                       # byte maps: jumps at m/256
                d = abs(v * 256.0 - np.floor(v * 256.0 + 0.5)) / 256.0
            for k in range(kink_tab.shape[1]):
                p = kink_tab[i, k]
                if not np.isnan(p) and abs(v - p) < d:
                    d = abs(v - p)
            if d < mind[i]:
                mind[i] = d
            for q in range(deltas.shape[0]):
                if d < deltas[q]:
                    near[i, q] += 1
        w = 2.6 * x[2] - 2.4 * (x[2] * x[2] * x[2])
        if w >= 1.0 or w <= 0.0:
            f3_flat += 1
        gen.core_maps(x, F)
        for i in range(N_DIM):
            g = SELF_W * F[i] + NEIGH_W * (F[(i - 1) % N_DIM] + F[(i + 1) % N_DIM] + F[(i + 6) % N_DIM])
            if g <= CLIP_LO or g >= CLIP_HI:
                lattice_clip += 1
        gen.lattice_step(x, F, xn, SELF_W, NEIGH_W)
        x[:] = xn
    return near, mind, f3_flat, lattice_clip


def nonsmooth_task(args):
    idx, n_steps = args
    deltas = np.array([1e-9, 1e-6, 1e-3])
    near, mind, f3, clip = nonsmooth_counts(gen.key_to_state(bytes.fromhex(KEYS[idx])), 2500, n_steps,
                                            KINK_TAB, deltas)
    return near.tolist(), mind.tolist(), int(f3), int(clip)


def nonsmooth(n_keys=50, n_steps=100_000):
    with ProcessPoolExecutor(NPROC) as ex:
        res = list(ex.map(nonsmooth_task, [(i, n_steps) for i in range(n_keys)]))
    near = np.sum([np.array(r[0]) for r in res], axis=0)
    total = n_keys * n_steps
    return {"keys": n_keys, "steps_per_key": n_steps, "deltas": [1e-9, 1e-6, 1e-3],
            "nodes_with_kinks": {str(i + 1): KINKS.get(i, "byte boundaries m/256" if i in (8, 11) else None)
                                 for i in range(12)},
            "fraction_near_per_node": {str(i + 1): (near[i] / total).tolist() for i in range(12)},
            "fraction_any_node_within_1e-9": float(near[:, 0].sum() / total),
            "min_distance_per_node": {str(i + 1): float(min(r[1][i] for r in res)) for i in range(12)},
            "f3_flat_fraction": float(sum(r[2] for r in res) / total),
            "lattice_clip_fraction": float(sum(r[3] for r in res) / (total * 12))}


# ------------------------------------------------------------------------------------ precision
getcontext().prec = 50
D = Decimal
PI_D = D("3.14159265358979323846264338327950288419716939937510582097494459")


def _sin_d(a):                      # Taylor series, |a| <= pi/4 after reduction
    term, s, n, a2 = a, a, 1, a * a
    while abs(term) > D(10) ** -55:
        term = -term * a2 / ((2 * n) * (2 * n + 1))
        s += term
        n += 1
    return s


def _cos_d(a):
    term, s, n, a2 = D(1), D(1), 1, a * a
    while abs(term) > D(10) ** -55:
        term = -term * a2 / ((2 * n - 1) * (2 * n))
        s += term
        n += 1
    return s


def sinpi_d(t):                     # sin(pi t), 0 <= t < 2
    sign = 1
    if t >= 1:
        t -= 1
        sign = -1
    if t > D("0.5"):
        t = 1 - t
    if t <= D("0.25"):
        return sign * _sin_d(PI_D * t)
    return sign * _cos_d(PI_D * (D("0.5") - t))


def cospi_d(t):                     # cos(pi t), 0 <= t < 2
    t = t % 2
    return sinpi_d((t + D("0.5")) % 2)


class Arith:
    """Map values and derivatives in binary64 ('double'), in 50-digit decimal ('dec50'), or in binary64
    with the state rounded to binary32 after every step ('single')."""

    def __init__(self, kind):
        self.kind = kind
        if kind == "dec50":
            self.c = D
            self.sinpi, self.cospi, self.sqrt = sinpi_d, cospi_d, (lambda v: v.sqrt())
            self.ln = lambda v: v.ln()
            self.pi = PI_D
        else:
            self.c = float
            self.sinpi = pmath.sinpi
            self.cospi = lambda t: math.cos(math.pi * t)
            self.sqrt, self.ln, self.pi = math.sqrt, math.log, math.pi

    def maps(self, x):
        c = self.c
        F = [None] * 12
        F[0] = c("3.99") * x[0] * (1 - x[0])
        F[1] = self.sinpi(x[1]) / 2 + c("0.5")
        v = c("2.6") * x[2] - c("2.4") * x[2] * x[2] * x[2]
        F[2] = min(max(v, c(0)), c(1))
        F[3] = 2 * x[3] if x[3] < c("0.5") else 2 * (1 - x[3])
        y = 2 * x[4] - 1
        F[4] = (y * (4 * y * y - 3) + 1) / 2
        F[5] = (c("3.7") * x[5]) % 1
        F[6] = self.sqrt(abs(self.sinpi(x[6])))
        F[7] = (x[7] + c("0.1") - c("0.5") / (2 * self.pi) * self.sinpi((2 * x[7]) % 2)) % 1
        F[8] = c(int(RULE30[int(256 * x[8])])) / 256
        mu = c("3.7") + c("0.29") * self.sinpi((2 * x[10]) % 2)
        F[9] = mu * x[9] * (1 - x[9])
        F[10] = (c("0.9") / (x[10] * x[10] + c("0.15"))) % 1
        F[11] = c(int(REV8[int(256 * x[11])])) / 256
        return F

    def derivs(self, x):
        """d[i] = df_i/dx_i, plus the cross term df_10/dx_11."""
        c = self.c
        d = [c(0)] * 12
        d[0] = c("3.99") * (1 - 2 * x[0])
        d[1] = self.pi / 2 * self.cospi(x[1])
        v = c("2.6") * x[2] - c("2.4") * x[2] ** 3
        d[2] = c("2.6") - c("7.2") * x[2] * x[2] if c(0) < v < c(1) else c(0)
        d[3] = c(2) if x[3] < c("0.5") else c(-2)
        y = 2 * x[4] - 1
        d[4] = 12 * y * y - 3
        d[5] = c("3.7")
        d[6] = self.pi * self.cospi(x[6]) / (2 * self.sqrt(self.sinpi(x[6])))
        d[7] = 1 - c("0.5") * self.cospi((2 * x[7]) % 2)
        mu = c("3.7") + c("0.29") * self.sinpi((2 * x[10]) % 2)
        d[9] = mu * (1 - 2 * x[9])
        cross = c("0.29") * 2 * self.pi * self.cospi((2 * x[10]) % 2) * x[9] * (1 - x[9])
        d[10] = -c("1.8") * x[10] / (x[10] * x[10] + c("0.15")) ** 2
        return d, cross

    def step(self, x):
        c = self.c
        F = self.maps(x)
        sw, nw = c("0.9"), c(1) / 10 / 3
        lo, hi = c("1e-9"), 1 - c("1e-9")
        out, clipped = [], []
        for i in range(12):
            g = sw * F[i] + nw * (F[(i - 1) % 12] + F[(i + 1) % 12] + F[(i + 6) % 12])
            clipped.append(g <= lo or g >= hi)
            g = min(max(g, lo), hi)
            if self.kind == "single":
                g = float(np.float32(g))
            out.append(g)
        return out, clipped


def lyapunov_generic(kind, x0, n_transient, n_steps):
    A = Arith(kind)
    c = A.c
    x = [c(repr(float(v))) if kind == "dec50" else float(v) for v in x0]
    if kind == "single":
        x = [float(np.float32(v)) for v in x]
    for _ in range(n_transient):
        x, _ = A.step(x)
    Q = [[c(1) if i == j else c(0) for j in range(12)] for i in range(12)]      # Q[i][k], columns k
    logs = [c(0)] * 12
    sw, nw = c("0.9"), c(1) / 10 / 3
    for _ in range(n_steps):
        d, cross = A.derivs(x)
        xn, clipped = A.step(x)
        DQ = [[d[i] * Q[i][k] for k in range(12)] for i in range(12)]          # diagonal part
        DQ[9] = [DQ[9][k] + cross * Q[10][k] for k in range(12)]                # df_10 / dx_11
        Z = []
        for i in range(12):
            if clipped[i]:
                Z.append([c(0)] * 12)
            else:
                Z.append([sw * DQ[i][k] + nw * (DQ[(i - 1) % 12][k] + DQ[(i + 1) % 12][k] + DQ[(i + 6) % 12][k])
                          for k in range(12)])
        cols = [[Z[i][k] for i in range(12)] for k in range(12)]
        newcols = []
        for k in range(12):                         # modified Gram-Schmidt
            v = cols[k]
            for q in newcols:
                p = sum(a * b for a, b in zip(v, q))
                v = [a - p * b for a, b in zip(v, q)]
            nrm = A.sqrt(sum(a * a for a in v))
            if nrm == 0:
                nrm = c("1e-300") if kind != "dec50" else D("1e-300")
            logs[k] += A.ln(nrm)
            newcols.append([a / nrm for a in v])
        Q = [[newcols[k][i] for k in range(12)] for i in range(12)]
        x = xn
    return [float(v / n_steps) for v in logs]


def precision_task(args):
    kind, idx = args
    t = time.time()
    le = lyapunov_generic(kind, list(gen.key_to_state(bytes.fromhex(KEYS[idx]))), 500, 3000)
    return kind, idx, le, time.time() - t


def precision(n_keys=3):
    tasks = [(k, i) for i in range(n_keys) for k in ("single", "double", "dec50")]
    with ProcessPoolExecutor(NPROC) as ex:
        res = list(ex.map(precision_task, tasks))
    out = {}
    for kind, idx, le, sec in res:
        le_s = sorted(le, reverse=True)
        out.setdefault(kind, []).append({"key_idx": idx, "le": le_s, "lmax": le_s[0],
                                         "n_pos": sum(v > 1e-3 for v in le_s), "sum": sum(le_s),
                                         "seconds": round(sec, 1)})
    return {"transient": 500, "steps": 3000, "by_precision": out}


# ------------------------------------------------------------------------------------ params
PARAM_NAMES = ["r (f1, 3.99)", "a (f3, 2.6)", "b (f3, 2.4)", "slope (f4, 2)", "beta (f6, 3.7)",
               "Omega (f8, 0.1)", "K (f8, 0.5)", "mu0 (f10, 3.7)", "A (f10, 0.29)", "c (f11, 0.9)",
               "d (f11, 0.15)"]
P0 = np.array([3.99, 2.6, 2.4, 2.0, 3.7, 0.1, 0.5, 3.7, 0.29, 0.9, 0.15])


@njit(cache=True)
def pmaps(x, F, d, p):
    """Maps and diagonal derivatives with parameters p (d[12] holds df_10/dx_11)."""
    tp = 2.0 * np.pi
    F[0] = p[0] * x[0] * (1.0 - x[0]);                 d[0] = p[0] * (1.0 - 2.0 * x[0])
    F[1] = np.sin(np.pi * x[1]) / 2.0 + 0.5;           d[1] = 0.5 * np.pi * np.cos(np.pi * x[1])
    v = p[1] * x[2] - p[2] * x[2] ** 3
    F[2] = min(max(v, 0.0), 1.0);                      d[2] = p[1] - 3.0 * p[2] * x[2] ** 2 if 0.0 < v < 1.0 else 0.0
    F[3] = p[3] * x[3] if x[3] < 0.5 else p[3] * (1.0 - x[3])
    d[3] = p[3] if x[3] < 0.5 else -p[3]
    y = 2.0 * x[4] - 1.0
    F[4] = (y * (4.0 * y * y - 3.0) + 1.0) / 2.0;      d[4] = 12.0 * y * y - 3.0
    F[5] = (p[4] * x[5]) % 1.0;                        d[5] = p[4]
    sv = np.sin(np.pi * x[6])
    F[6] = np.sqrt(abs(sv));                           d[6] = np.pi * np.cos(np.pi * x[6]) / (2.0 * np.sqrt(abs(sv)) + 1e-300)
    F[7] = (x[7] + p[5] - (p[6] / tp) * np.sin(tp * x[7])) % 1.0
    d[7] = 1.0 - p[6] * np.cos(tp * x[7])
    F[8] = RULE30[int(256.0 * x[8])] / 256.0;          d[8] = 0.0
    mu = p[7] + p[8] * np.sin(tp * x[10])
    F[9] = mu * x[9] * (1.0 - x[9]);                   d[9] = mu * (1.0 - 2.0 * x[9])
    d[12] = p[8] * tp * np.cos(tp * x[10]) * x[9] * (1.0 - x[9])
    q = x[10] * x[10] + p[10]
    F[10] = (p[9] / q) % 1.0;                          d[10] = -2.0 * p[9] * x[10] / (q * q)
    F[11] = REV8[int(256.0 * x[11])] / 256.0;          d[11] = 0.0


@njit(cache=True)
def plyap(x0, p, n_transient, n_steps):
    x = x0.copy()
    xn = np.empty(12)
    F = np.empty(12)
    d = np.zeros(13)
    for _ in range(n_transient):
        pmaps(x, F, d, p)
        for i in range(12):
            g = SELF_W * F[i] + NEIGH_W * (F[(i - 1) % 12] + F[(i + 1) % 12] + F[(i + 6) % 12])
            xn[i] = min(max(g, CLIP_LO), CLIP_HI)
        x[:] = xn
    Q = np.eye(12)
    logs = np.zeros(12)
    DQ = np.empty((12, 12))
    Z = np.empty((12, 12))
    for _ in range(n_steps):
        pmaps(x, F, d, p)
        for i in range(12):
            for k in range(12):
                DQ[i, k] = d[i] * Q[i, k]
        for k in range(12):
            DQ[9, k] += d[12] * Q[10, k]
        for i in range(12):
            g = SELF_W * F[i] + NEIGH_W * (F[(i - 1) % 12] + F[(i + 1) % 12] + F[(i + 6) % 12])
            clipped = g <= CLIP_LO or g >= CLIP_HI
            xn[i] = min(max(g, CLIP_LO), CLIP_HI)
            for k in range(12):
                Z[i, k] = 0.0 if clipped else SELF_W * DQ[i, k] + NEIGH_W * (DQ[(i - 1) % 12, k] + DQ[(i + 1) % 12, k]
                                                                             + DQ[(i + 6) % 12, k])
        for k in range(12):
            for j in range(k):
                pr = 0.0
                for i in range(12):
                    pr += Z[i, k] * Q[i, j]
                for i in range(12):
                    Z[i, k] -= pr * Q[i, j]
            nrm = 0.0
            for i in range(12):
                nrm += Z[i, k] * Z[i, k]
            nrm = np.sqrt(nrm)
            if nrm == 0.0:
                nrm = 1e-300
            logs[k] += np.log(nrm)
            for i in range(12):
                Q[i, k] = Z[i, k] / nrm
        x[:] = xn
    return logs / n_steps


def params_task(args):
    j, f, idx = args
    p = P0.copy()
    if j >= 0:
        p[j] *= f
    le = np.sort(plyap(gen.key_to_state(bytes.fromhex(KEYS[idx])), p, 2500, 10_000))[::-1]
    return j, f, idx, float(le[0]), int(np.sum(le > 1e-3)), float(le.sum())


def params(n_keys=10):
    tasks = [(-1, 1.0, i) for i in range(n_keys)]
    tasks += [(j, f, i) for j in range(len(P0)) for f in (0.95, 0.99, 1.01, 1.05) for i in range(n_keys)]
    with ProcessPoolExecutor(NPROC) as ex:
        res = list(ex.map(params_task, tasks))
    base = [r for r in res if r[0] == -1]
    out = {"keys": n_keys, "steps": 10_000,
           "nominal": {"lmax_median": float(np.median([r[3] for r in base])),
                       "n_pos_min": min(r[4] for r in base), "n_pos_max": max(r[4] for r in base)},
           "perturbed": []}
    for j in range(len(P0)):
        for f in (0.95, 0.99, 1.01, 1.05):
            rr = [r for r in res if r[0] == j and r[1] == f]
            out["perturbed"].append({"parameter": PARAM_NAMES[j], "factor": f,
                                     "lmax_median": float(np.median([r[3] for r in rr])),
                                     "lmax_min": float(min(r[3] for r in rr)),
                                     "n_pos_min": min(r[4] for r in rr), "n_pos_max": max(r[4] for r in rr)})
    return out


# ------------------------------------------------------------------------------------ periods
@njit(cache=True)
def step_round(x, F, xn, single):
    gen.lattice_step(x, F, xn, SELF_W, NEIGH_W)
    if single:
        for i in range(N_DIM):
            xn[i] = np.float64(np.float32(xn[i]))
    x[:] = xn


@njit(cache=True)
def brent(x0, single, max_steps):
    """(transient, period) of the eventual cycle, or (-1, 0) if none within max_steps."""
    F = np.empty(N_DIM)
    xn = np.empty(N_DIM)
    tort = x0.copy()
    if single:
        for i in range(N_DIM):
            tort[i] = np.float64(np.float32(tort[i]))
    hare = tort.copy()
    step_round(hare, F, xn, single)
    power = 1
    lam = 1
    steps = 0
    while steps < max_steps:
        same = True
        for i in range(N_DIM):
            if tort[i] != hare[i]:
                same = False
                break
        if same:
            break
        if power == lam:
            tort[:] = hare
            power *= 2
            lam = 0
        step_round(hare, F, xn, single)
        lam += 1
        steps += 1
    if steps >= max_steps:
        return -1, 0
    # transient length mu
    tort = x0.copy()
    if single:
        for i in range(N_DIM):
            tort[i] = np.float64(np.float32(tort[i]))
    hare = tort.copy()
    for _ in range(lam):
        step_round(hare, F, xn, single)
    mu = 0
    while True:
        same = True
        for i in range(N_DIM):
            if tort[i] != hare[i]:
                same = False
                break
        if same:
            break
        step_round(tort, F, xn, single)
        step_round(hare, F, xn, single)
        mu += 1
    return mu, lam


def periods_task(args):
    idx, single, max_steps = args
    mu, lam = brent(gen.key_to_state(bytes.fromhex(KEYS[idx])), single, max_steps)
    return idx, single, int(mu), int(lam)


def periods(n_keys=50, max_steps=10_000_000):
    tasks = [(i, s, max_steps) for i in range(n_keys) for s in (True, False)]
    with ProcessPoolExecutor(NPROC) as ex:
        res = list(ex.map(periods_task, tasks))
    out = {"keys": n_keys, "max_steps": max_steps}
    for s, name in ((True, "binary32 state"), (False, "binary64 state")):
        rr = [r for r in res if r[1] == s]
        found = [r for r in rr if r[3] > 0]
        out[name] = {"cycles_found": len(found),
                     "periods": sorted(r[3] for r in found), "transients": sorted(r[2] for r in found),
                     "median_period": float(np.median([r[3] for r in found])) if found else None,
                     "median_transient": float(np.median([r[2] for r in found])) if found else None}
    return out


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for name, fn in (("nonsmooth", nonsmooth), ("params", params), ("periods", periods), ("precision", precision)):
        if what in (name, "all"):
            t = time.time()
            res[name] = fn()
            res[name]["seconds"] = round(time.time() - t)
            json.dump(res, open(OUT, "w"), indent=1)
            print(name, json.dumps(res[name])[:1500], flush=True)


if __name__ == "__main__":
    main()
