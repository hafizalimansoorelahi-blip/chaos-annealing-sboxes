"""Revised generator (v2, December 2026 revision).

Changes against the first generator in core.py:
  * portable arithmetic: the maps and the Metropolis rule use sbox12d/pmath.py, so only
    correctly rounded IEEE-754 operations are involved and the S-boxes are bit-identical on every
    IEEE-754 platform; the scalar outputs are summed in a fixed order instead of by BLAS;
  * no power map: the ranking permutation P itself is the initial S-box S0;
  * constrained Stage 4: the coordinate-weighted annealing may reject a swap that would
    raise the largest Walsh value of any component (i.e. lower the vectorial nonlinearity) or the
    differential uniformity above their Stage-3 values.

Pipeline for one 512-bit key K:
  Stage 1  x(0) = SHAKE-256(K) -> 12 x 52-bit values; 2500 lattice steps; s_t for the last 256 steps
  Stage 2  P = ranking of (s_t); S0 = P
  Stage 3  chaos-driven annealing, all 255 components, Walsh threshold 40, DU term (10^6 swaps)
  Stage 4  hybrid annealing, coordinates weighted 81, threshold 32, DU term (10^6 swaps),
           constrained (default) or unconstrained; then the optimal output linear transform and
           the smallest admissible output constant.
"""
import hashlib
import math

import numpy as np
from numba import njit

from . import pmath
from .core import (ALL_COMPONENTS, COORDINATES_ONLY, N_DIM, N_ITER, N_OUT, CLIP_LO, CLIP_HI, SELF_W,
                   NEIGH_W, WEIGHTS, RULE30, REV8, SIGNS32, walsh_matrix, ddt_matrix, ddt_swap, _top,
                   _penalty)

sinpi = njit(cache=True)(pmath.sinpi)
exp_neg = njit(cache=True)(pmath.exp_neg)
chebyshev3 = njit(cache=True)(pmath.chebyshev3)
CIRCLE_K = pmath.CIRCLE_K


@njit(cache=True)
def core_maps(x, F):
    """f1..f12 of Eqs. (2)-(13), portable evaluation (identical to pmath.maps_portable)."""
    F[0] = 3.99 * x[0] * (1.0 - x[0])
    F[1] = sinpi(x[1]) / 2.0 + 0.5
    v = 2.6 * x[2] - 2.4 * (x[2] * x[2] * x[2])
    F[2] = min(max(v, 0.0), 1.0)
    F[3] = 2.0 * x[3] if x[3] < 0.5 else 2.0 * (1.0 - x[3])
    F[4] = chebyshev3(x[4])
    F[5] = (3.7 * x[5]) % 1.0
    F[6] = math.sqrt(abs(sinpi(x[6])))
    F[7] = (x[7] + 0.1 - CIRCLE_K * sinpi(2.0 * x[7])) % 1.0
    F[8] = RULE30[int(256.0 * x[8])] / 256.0
    mu = 3.7 + 0.29 * sinpi(2.0 * x[10])
    F[9] = mu * x[9] * (1.0 - x[9])
    F[10] = (0.9 / (x[10] * x[10] + 0.15)) % 1.0
    F[11] = REV8[int(256.0 * x[11])] / 256.0


@njit(cache=True)
def lattice_step(x, F, xn, self_w, neigh_w):
    core_maps(x, F)
    for i in range(N_DIM):
        g = self_w * F[i] + neigh_w * (F[(i - 1) % N_DIM] + F[(i + 1) % N_DIM] + F[(i + 6) % N_DIM])
        xn[i] = min(max(g, CLIP_LO), CLIP_HI)


@njit(cache=True)
def scalar_output(x):
    s = 0.0
    for i in range(N_DIM):
        s += WEIGHTS[i] * x[i]
    return s % 1.0


@njit(cache=True)
def run_orbit(x0, n_iter, n_keep, self_w, neigh_w):
    """Returns the scalar outputs of the last n_keep steps and the final state."""
    x = x0.copy()
    xn = np.empty(N_DIM)
    F = np.empty(N_DIM)
    s = np.empty(n_keep)
    for t in range(n_iter):
        lattice_step(x, F, xn, self_w, neigh_w)
        x[:] = xn
        k = t - (n_iter - n_keep)
        if k >= 0:
            s[k] = scalar_output(x)
    return s, x


def key_to_state(key):
    """SHAKE-256(K) -> 12 values of 52 bits, x_i(0) = (c_i + 1/2) / 2^52."""
    assert len(key) == 64
    h = hashlib.shake_256(key).digest(8 * N_DIM)
    return np.array([((int.from_bytes(h[8 * i:8 * i + 8], "big") >> 12) + 0.5) / float(1 << 52)
                     for i in range(N_DIM)])


def ranking(s):
    """Eq. (8): P = argsort(s_0, ..., s_255), stable (ties, probability < 1e-9, keep index order).
    P lists the sample indices in increasing order of their values."""
    return np.argsort(s, kind="stable").astype(np.int64)


@njit(cache=True)
def cd_sa(S_init, x_state, self_w, neigh_w, T0, alpha, T_min, epoch, n_iters, threshold, du_weight,
          du_target, comp_w, wcap, du_cap):
    """Chaos-driven annealing over bijective S-boxes.

    Cost = sum_b comp_w[b] max(0, max_a |W[b,a]| - threshold)^2 + du_weight (DU - du_target)^2.
    The swap (i, j) and the uniform r come from the continued orbit: U = floor(2^40 s_t),
    i = U mod 256, j = floor(U / 2^8) mod 256, r = (floor(U / 2^16) mod 2^24) / 2^24.
    A swap is rejected outright if it makes max_{b != 0, a} |W[b,a]| exceed wcap or DU exceed
    du_cap (use wcap = du_cap = 256 for no constraint); otherwise the Metropolis rule applies.
    """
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
    xn = np.empty(N_DIM)
    F = np.empty(N_DIM)
    newmax = np.empty(256, dtype=np.int64)
    ub = np.empty(256, dtype=np.int32)
    va = np.empty(256, dtype=np.int32)
    T = T0
    accepted = 0
    rejected_cap = 0
    trace = np.empty(((n_iters + 999) // 1000, 4))
    for it in range(n_iters):
        if it > 0 and it % epoch == 0:
            T = max(T_min, alpha * T)
        if it % 1000 == 0:
            k = it // 1000
            trace[k, 0] = it
            trace[k, 1] = cost
            trace[k, 2] = 128 - wmax[1:].max() // 2
            trace[k, 3] = du
        lattice_step(x, F, xn, self_w, neigh_w)
        x[:] = xn
        U = np.int64(scalar_output(x) * 1099511627776.0)   # 2^40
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
            rejected_cap += 1
            continue
        ddt_swap(D, cnt, S, i, j)
        new_du = _top(cnt, du + 4)
        if new_du > du_cap:
            ddt_swap(D, cnt, S, i, j)
            rejected_cap += 1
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
            accepted += 1
            if cost < best_cost:
                best_cost = cost
                best_S[:] = S
        else:
            ddt_swap(D, cnt, S, i, j)
    return best_S, best_cost, accepted, rejected_cap, trace


STAGE3 = dict(T0=100.0, alpha=0.97, T_min=0.3, epoch=5000, n_iters=1_000_000, threshold=40,
              du_weight=1000, du_target=2)
STAGE4 = dict(STAGE3, threshold=32)
STAGE4_WEIGHTS = (1 + 80 * COORDINATES_ONLY).astype(np.int64)


def anneal(S, x_state, cfg, comp_w, wcap=256, du_cap=256):
    return cd_sa(np.asarray(S, np.int64), x_state, SELF_W, NEIGH_W, cfg["T0"], cfg["alpha"], cfg["T_min"],
                 cfg["epoch"], cfg["n_iters"], cfg["threshold"], cfg["du_weight"], cfg["du_target"],
                 comp_w, wcap, du_cap)


def walsh_max(S):
    W = walsh_matrix(np.asarray(S, np.int64))
    return int(np.abs(W[1:]).max())


def differential_uniformity(S):
    D = ddt_matrix(np.asarray(S, np.int64))
    return int(D[1:].max())


def component_nls(S):
    W = walsh_matrix(np.asarray(S, np.int64))
    return 128 - np.abs(W).max(axis=1) // 2


def best_output_basis(S):
    """Rows b_0..b_7 of the invertible matrix A: greedy max-NL basis of the component space
    (optimal because linearly independent sets form a matroid); ties broken by the smaller b."""
    nl = component_nls(S)
    order = sorted(range(1, 256), key=lambda b: (-nl[b], b))
    basis, reduced = [], []
    for b in order:
        v = b
        for r in reduced:
            v = min(v, v ^ r)
        if v:
            reduced.append(v)
            reduced.sort(reverse=True)
            basis.append(b)
            if len(basis) == 8:
                break
    return basis


def apply_output_rows(S, rows):
    S = np.asarray(S, np.int64)
    out = np.zeros(256, np.int64)
    for j, b in enumerate(rows):
        out |= np.array([bin(b & s).count("1") & 1 for s in S], np.int64) << j
    return out


def output_constant(T):
    """Smallest c with T(x) xor c != x and != x xor 0xFF for all x, i.e. c outside T(F) union
    (T(F) xor 0xFF) where T(x) = A S(x) xor x. If no such c exists (possible in principle), the
    smallest c minimising the number of fixed plus opposite fixed points is returned."""
    x = np.arange(256)
    best = None
    for c in range(256):
        n = int(np.sum((T ^ c) == x) + np.sum((T ^ c) == (x ^ 0xFF)))
        if n == 0:
            return c, 0, None
        if best is None or n < best[1]:
            best = (c, n)
    return best[0], best[1], "no admissible constant"


def admissible_constants(T):
    x = np.arange(256)
    return [c for c in range(256) if not np.any((T ^ c) == x) and not np.any((T ^ c) == (x ^ 0xFF))]


def pipeline(key, constrained=True, stage3=None, stage4=None, return_all=False):
    """Full revised pipeline for one 512-bit key. Returns the final S-box (and every stage)."""
    stage3 = stage3 or STAGE3
    stage4 = stage4 or STAGE4
    s, x_fin = run_orbit(key_to_state(key), N_ITER, N_OUT, SELF_W, NEIGH_W)
    P = ranking(s)
    S3, _, acc3, _, _ = anneal(P, x_fin, stage3, ALL_COMPONENTS)
    if constrained:
        wcap, du_cap = walsh_max(S3), differential_uniformity(S3)
    else:
        wcap, du_cap = 256, 256
    S4a, _, acc4, rej4, _ = anneal(S3, x_fin, stage4, STAGE4_WEIGHTS, wcap, du_cap)
    rows = best_output_basis(S4a)
    T = apply_output_rows(S4a, rows)
    c, n_fp, note = output_constant(T)
    final = T ^ c
    if not return_all:
        return final
    return {"P": P, "S3": S3, "S4a": S4a, "rows": rows, "c": c, "fixed_after_c": n_fp, "note": note,
            "final": final, "accepted3": int(acc3), "accepted4": int(acc4), "rejected_cap4": int(rej4),
            "n_admissible_c": len(admissible_constants(T))}
