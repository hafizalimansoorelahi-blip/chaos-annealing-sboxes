"""Quantum-attack (post-quantum) evaluation of an 8-bit S-box: the six tests.

T1 nonlinearity / Walsh spectrum   - coordinate and vectorial NL, max |W|, Fourier-sampling peak
T2 differential uniformity / DDT    - DU, DDT spectrum
T3 algebraic degree and immunity    - ANF degrees, component AI, graph AI (# quadratic equations),
                                      univariate polynomial weight over GF(2^8)
T4 SAC / BIC                        - from metrics.analyse
T5 Simon / periodicity              - periods, linear structures, autocorrelation, absolute indicator
T6 fixed points / invariants        - fixed points, cycles, invariant affine subspaces of every dimension
"""
import itertools
from math import comb

import numpy as np
from numba import njit

from .core import walsh_matrix, ddt_matrix, fwht_inplace, gf_mul
from .metrics import analyse, anf_degree, cycles

# ------------------------------------------------------------------ T3 ----


def _rank_gf2(rows):
    """Rank of a list of Python-int bit rows over GF(2)."""
    rank, pivots = 0, {}
    for r in rows:
        while r:
            h = r.bit_length() - 1
            if h in pivots:
                r ^= pivots[h]
            else:
                pivots[h] = r
                rank += 1
                break
    return rank


def _monomials(nvars, deg):
    return [m for d in range(deg + 1) for m in itertools.combinations(range(nvars), d)]


def _eval_rows(points, monos):
    """Row k = bitmask over monomials evaluated at points[k] (points as int bit-vectors)."""
    rows = []
    for p in points:
        r = 0
        for j, m in enumerate(monos):
            if all((p >> v) & 1 for v in m):
                r |= 1 << j
        rows.append(r)
    return rows


MONO8_3 = _monomials(8, 3)                     # 93 monomials of degree <= 3 in 8 variables


def algebraic_immunity(f):
    """AI of an 8-variable Boolean function (0/1 truth table); AI <= 4 for n = 8."""
    for d in (1, 2, 3):
        monos = [m for m in MONO8_3 if len(m) <= d]
        for target in (1, 0):                  # annihilators of f and of f + 1
            pts = [x for x in range(256) if f[x] == target]
            if _rank_gf2(_eval_rows(pts, monos)) < len(monos):
                return d
    return 4


def component_ai(S):
    S = np.asarray(S)
    ais = []
    for b in range(1, 256):
        f = [bin(b & int(s)).count("1") & 1 for s in S]
        ais.append(algebraic_immunity(f))
    return min(ais), float(np.mean(ais))


MONO16_2 = _monomials(16, 2)                   # 137 monomials in (x0..x7, y0..y7)


def quadratic_equations(S):
    """Number of linearly independent quadratic equations in input and output bits (graph of S)."""
    pts = [x | (int(S[x]) << 8) for x in range(256)]
    return len(MONO16_2) - _rank_gf2(_eval_rows(pts, MONO16_2))


def univariate_terms(S):
    """Nonzero coefficients of the interpolation polynomial of S over GF(2^8) (0x11B)."""
    pw = np.zeros((256, 256), dtype=np.int64)  # pw[x, e] = x^e
    for x in range(256):
        v = 1
        for e in range(256):
            pw[x, e] = v
            v = gf_mul(v, x)
    terms = [int(S[0])]                                         # c_0 = S(0)
    for i in range(1, 255):                                    # c_i = sum_x S(x) x^(255-i)
        c = 0
        for x in range(1, 256):
            c ^= gf_mul(int(S[x]), int(pw[x, 255 - i]))
        terms.append(c)
    c255 = 0
    for x in range(256):
        c255 ^= int(S[x])
    terms.append(c255)
    return sum(1 for c in terms if c), terms

# ------------------------------------------------------------------ T5 ----


@njit(cache=True)
def autocorrelation_stats(W):
    """AC_b(a) = (1/256) sum_u W_b(u)^2 (-1)^{a.u}; returns absolute indicator, linear structures, max sigma."""
    v = np.empty(256, dtype=np.int64)
    abs_ind = 0
    lin_struct = 0
    sigma_max = 0
    for b in range(1, 256):
        for u in range(256):
            v[u] = W[b, u] * W[b, u]
        fwht_inplace(v)
        sigma = 0
        for a in range(256):
            ac = v[a] // 256
            sigma += ac * ac
            if a > 0:
                if abs(ac) > abs_ind:
                    abs_ind = abs(ac)
                if abs(ac) == 256:
                    lin_struct += 1
        if sigma > sigma_max:
            sigma_max = sigma
    return abs_ind, lin_struct, sigma_max


def periodicity(S):
    S = np.asarray(S, np.int64)
    x = np.arange(256)
    periods = [s for s in range(1, 256) if np.all(S[x ^ s] == S)]
    const_diff = [a for a in range(1, 256) if len(set((S ^ S[x ^ a]).tolist())) == 1]
    W = walsh_matrix(S)
    abs_ind, lin_struct, sigma_max = autocorrelation_stats(W)
    return {"periods": len(periods), "constant_difference_directions": len(const_diff),
            "linear_structures": int(lin_struct), "absolute_indicator": int(abs_ind),
            "sum_of_squares_max": int(sigma_max)}

# ------------------------------------------------------------------ T6 ----


def _subspaces(d):
    """All d-dimensional linear subspaces of GF(2)^8 as arrays of their 2^d elements (RREF enumeration)."""
    out = []
    for piv in itertools.combinations(range(8), d):
        pivset = set(piv)
        free = [[c for c in range(p) if c not in pivset] for p in piv]
        for bits in itertools.product(*[itertools.product((0, 1), repeat=len(f)) for f in free]):
            rows = [(1 << p) | sum(b << c for b, c in zip(bb, f)) for p, f, bb in zip(piv, free, bits)]
            span = [0]
            for r in rows:
                span = span + [s ^ r for s in span]
            out.append(span)
    return np.array(out, dtype=np.int64)


SUBSPACES = None


@njit(cache=True)
def _invariant_count(S, E):
    """Count subspaces U (rows of E) with S(c + U) = t + U for some coset, and the number of such cosets."""
    n_sub, k = E.shape
    mask = np.zeros(256, dtype=np.bool_)
    seen = np.zeros(256, dtype=np.bool_)
    subs_with = 0
    cosets = 0
    linear = 0
    for s in range(n_sub):
        for j in range(k):
            mask[E[s, j]] = True
        seen[:] = False
        hit = False
        for c in range(256):
            if seen[c]:
                continue
            t0 = S[c]
            ok = True
            for j in range(k):
                x = c ^ E[s, j]
                seen[x] = True
                if not mask[S[x] ^ t0]:
                    ok = False
            if ok:
                cosets += 1
                hit = True
                if c == 0 and mask[t0]:
                    linear += 1
        if hit:
            subs_with += 1
        for j in range(k):
            mask[E[s, j]] = False
    return subs_with, cosets, linear


def invariant_subspaces(S):
    global SUBSPACES
    if SUBSPACES is None:
        SUBSPACES = {d: _subspaces(d) for d in range(1, 8)}
    S = np.asarray(S, np.int64)
    res = {}
    for d, E in SUBSPACES.items():
        subs, cos, lin = _invariant_count(S, E)
        res[d] = {"subspaces": int(len(E)), "with_invariant_coset": int(subs), "invariant_cosets": int(cos),
                  "linear_invariant": int(lin)}
    return res

# ------------------------------------------------------------------ all ----


def pqc_report(S, full_ai=True):
    S = np.asarray(S, np.int64)
    m = analyse(S)
    W = walsh_matrix(S)
    wmax_coord = [int(np.abs(W[1 << j]).max()) for j in range(8)]
    wmax = int(np.abs(W[1:]).max())
    D = ddt_matrix(S)
    deg_coord = [anf_degree(((S >> j) & 1).astype(np.uint8)) for j in range(8)]
    out = {
        "T1": {"nl_coordinates": m["nl_coordinates"], "nl_coord_avg": m["nl_coord_avg"],
               "walsh_max_coordinates": wmax_coord, "nl_vectorial": m["nl_vectorial"], "walsh_max": wmax,
               "lp": m["lp"], "max_correlation": wmax / 256, "fourier_sampling_peak": (wmax / 256) ** 2,
               "quantum_linear_factor": 256 / (wmax / 2)},          # ~1/|bias| (Kaplan et al. 2016)
        "T2": {"du": m["du"], "dp": m["dp"], "ddt_spectrum": m["diff_spectrum"],
               "entries_at_du": int(np.sum(D[1:] == m["du"])),
               "quantum_differential_factor": float(np.sqrt(256 / m["du"]))},   # ~1/sqrt(DP)
        "T3": {"degree_coordinates": deg_coord, "degree": max(deg_coord),
               "degree_min_component": m["degree_min_component"],
               "quadratic_equations": quadratic_equations(S),
               "univariate_terms": univariate_terms(S)[0]},
        "T4": {"sac_mean": m["sac_mean"], "sac_min": m["sac_min"], "sac_max": m["sac_max"],
               "bic_nl_min": m["bic_nl_min"], "bic_nl_avg": m["bic_nl_avg"],
               "bic_sac_mean": m["bic_sac_mean"], "bic_sac_min": m["bic_sac_min"], "bic_sac_max": m["bic_sac_max"]},
        "T5": periodicity(S),
        "T6": {"bijective": m["bijective"], "fixed_points": m["fixed_points"],
               "opposite_fixed_points": m["opposite_fixed_points"], "cycles": cycles(S),
               "invariant_subspaces": invariant_subspaces(S)},
    }
    if full_ai:
        ai_min, ai_avg = component_ai(S)
        out["T3"]["component_ai_min"], out["T3"]["component_ai_avg"] = ai_min, ai_avg
        out["T3"]["graph_ai"] = 2 if out["T3"]["quadratic_equations"] > 0 else 3
    return out
