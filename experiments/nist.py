"""NIST SP 800-22 Rev. 1a test suite (15 tests) on the lattice output stream.

Bits: floor(s_t 2^32) as 32-bit words, t after the 2500-iteration transient,
one 10^6-bit sequence per key, 100 keys.
"""
import itertools
import json
import os
import sys

import numpy as np
from numba import njit
from scipy.special import erfc, gammaincc
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sbox12d.core import N_DIM, SELF_W, NEIGH_W, key_to_state, lattice_step, run_orbit, scalar_output  # noqa: E402
from sbox12d.batch import batch_keys  # noqa: E402

N_BITS = 1_000_000
ALPHA = 0.01


@njit(cache=True)
def stream_bits(x0, n_words):
    x = x0.copy()
    xn = np.empty(N_DIM)
    F = np.empty(N_DIM)
    bits = np.empty(32 * n_words, dtype=np.uint8)
    for t in range(n_words):
        lattice_step(x, F, xn, SELF_W, NEIGH_W)
        x[:] = xn
        u = np.int64(scalar_output(x) * 4294967296.0)
        for k in range(32):
            bits[32 * t + k] = (u >> (31 - k)) & 1
    return bits


def igamc(a, x):
    return float(gammaincc(a, x))


def frequency(e):
    s = np.sum(2 * e.astype(np.int64) - 1)
    return [float(erfc(abs(s) / np.sqrt(len(e)) / np.sqrt(2)))]


def block_frequency(e, M=128):
    N = len(e) // M
    pi = e[:N * M].reshape(N, M).mean(axis=1)
    return [igamc(N / 2, 4 * M * np.sum((pi - 0.5) ** 2) / 2)]


def _tdiv(a, b):
    return int(a / b)


def cumulative_sums(e):
    n = len(e)
    out = []
    for x in (2 * e.astype(np.int64) - 1, (2 * e.astype(np.int64) - 1)[::-1]):
        z = int(np.max(np.abs(np.cumsum(x))))
        nz = _tdiv(n, z)
        s1 = sum(norm.cdf((4 * k + 1) * z / np.sqrt(n)) - norm.cdf((4 * k - 1) * z / np.sqrt(n))
                 for k in range(_tdiv(-nz + 1, 4), _tdiv(nz - 1, 4) + 1))
        s2 = sum(norm.cdf((4 * k + 3) * z / np.sqrt(n)) - norm.cdf((4 * k + 1) * z / np.sqrt(n))
                 for k in range(_tdiv(-nz - 3, 4), _tdiv(nz - 1, 4) + 1))
        out.append(float(1 - s1 + s2))
    return out


def runs(e):
    n = len(e)
    pi = e.mean()
    if abs(pi - 0.5) >= 2 / np.sqrt(n):
        return [0.0]
    v = 1 + np.sum(e[1:] != e[:-1])
    return [float(erfc(abs(v - 2 * n * pi * (1 - pi)) / (2 * np.sqrt(2 * n) * pi * (1 - pi))))]


@njit(cache=True)
def _longest_runs(e, M):
    N = len(e) // M
    out = np.empty(N, dtype=np.int64)
    for b in range(N):
        best = 0
        cur = 0
        for i in range(b * M, (b + 1) * M):
            if e[i]:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
        out[b] = best
    return out


def longest_run(e):
    M, K = 10_000, 6
    pi = np.array([0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727])
    L = _longest_runs(e, M)
    v = np.array([np.sum(L <= 10)] + [np.sum(L == k) for k in range(11, 16)] + [np.sum(L >= 16)])
    N = len(L)
    return [igamc(K / 2, np.sum((v - N * pi) ** 2 / (N * pi)) / 2)]


@njit(cache=True)
def _gf2_ranks(e, n_mat):
    ranks = np.empty(n_mat, dtype=np.int64)
    rows = np.empty(32, dtype=np.uint64)
    for m in range(n_mat):
        base = m * 1024
        for r in range(32):
            v = np.uint64(0)
            for c in range(32):
                v = (v << np.uint64(1)) | np.uint64(e[base + 32 * r + c])
            rows[r] = v
        rank = 0
        for col in range(31, -1, -1):
            bit = np.uint64(1) << np.uint64(col)
            piv = -1
            for r in range(rank, 32):
                if rows[r] & bit:
                    piv = r
                    break
            if piv < 0:
                continue
            tmp = rows[rank]
            rows[rank] = rows[piv]
            rows[piv] = tmp
            for r in range(32):
                if r != rank and rows[r] & bit:
                    rows[r] ^= rows[rank]
            rank += 1
        ranks[m] = rank
    return ranks


def matrix_rank(e):
    N = len(e) // 1024
    r = _gf2_ranks(e, N)
    f32, f31 = np.sum(r == 32), np.sum(r == 31)
    p = (0.2888, 0.5776, 0.1336)
    chi2 = ((f32 - p[0] * N) ** 2 / (p[0] * N) + (f31 - p[1] * N) ** 2 / (p[1] * N)
            + (N - f32 - f31 - p[2] * N) ** 2 / (p[2] * N))
    return [float(np.exp(-chi2 / 2))]


def dft(e):
    n = len(e)
    m = np.abs(np.fft.fft(2 * e.astype(np.float64) - 1))[: n // 2]
    T = np.sqrt(np.log(1 / 0.05) * n)
    d = (np.sum(m < T) - 0.95 * n / 2) / np.sqrt(n * 0.95 * 0.05 / 4)
    return [float(erfc(abs(d) / np.sqrt(2)))]


def _aperiodic_templates(m=9):
    out = []
    for t in itertools.product((0, 1), repeat=m):
        if all(t[:m - k] != t[k:] for k in range(1, m)):
            out.append(int("".join(map(str, t)), 2))
    return out


TEMPLATES = _aperiodic_templates()
assert len(TEMPLATES) == 148


@njit(cache=True)
def _windows(e, m):
    n = len(e) - m + 1
    w = np.empty(n, dtype=np.int64)
    v = 0
    for i in range(m - 1):
        v = (v << 1) | e[i]
    mask = (1 << m) - 1
    for i in range(n):
        v = ((v << 1) | e[i + m - 1]) & mask
        w[i] = v
    return w


@njit(cache=True)
def _nonoverlap_counts(w, tpl, N, M, m):
    W = np.zeros(N, dtype=np.int64)
    for j in range(N):
        i = j * M
        end = (j + 1) * M - m + 1
        while i < end:
            if w[i] == tpl:
                W[j] += 1
                i += m
            else:
                i += 1
    return W


def non_overlapping_template(e, w, m=9, N=8):
    M = len(e) // N
    mu = (M - m + 1) / 2 ** m
    var = M * (1 / 2 ** m - (2 * m - 1) / 2 ** (2 * m))
    out = []
    for tpl in TEMPLATES:
        W = _nonoverlap_counts(w, tpl, N, M, m)
        out.append(igamc(N / 2, np.sum((W - mu) ** 2) / var / 2))
    return out


def overlapping_template(e, w, m=9, M=1032):
    N = len(e) // M
    pi = np.array([0.364091, 0.185659, 0.139381, 0.100571, 0.070432, 0.139865])
    ones = (1 << m) - 1
    v = np.zeros(6)
    for j in range(N):
        c = int(np.sum(w[j * M: j * M + M - m + 1] == ones))
        v[min(c, 5)] += 1
    return [igamc(5 / 2, np.sum((v - N * pi) ** 2 / (N * pi)) / 2)]


def universal(e, L=7, Q=1280):
    n = len(e)
    K = n // L - Q
    blocks = e[: (Q + K) * L].reshape(-1, L) @ (1 << np.arange(L - 1, -1, -1))
    T = np.zeros(2 ** L, dtype=np.int64)
    for i in range(Q):
        T[blocks[i]] = i + 1
    s = 0.0
    for i in range(Q, Q + K):
        s += np.log2(i + 1 - T[blocks[i]])
        T[blocks[i]] = i + 1
    fn = s / K
    c = 0.7 - 0.8 / L + (4 + 32 / L) * K ** (-3 / L) / 15
    sigma = c * np.sqrt(3.125 / K)
    return [float(erfc(abs(fn - 6.1962507) / (np.sqrt(2) * sigma)))]


def _pattern_counts(e, m):
    if m == 0:
        return np.array([len(e)])
    ext = np.concatenate([e, e[: m - 1]]).astype(np.int64)
    w = _windows(ext.astype(np.uint8), m)[: len(e)]
    return np.bincount(w, minlength=2 ** m)


def approximate_entropy(e, m=10):
    n = len(e)
    phi = []
    for mm in (m, m + 1):
        c = _pattern_counts(e, mm) / n
        c = c[c > 0]
        phi.append(np.sum(c * np.log(c)))
    apen = phi[0] - phi[1]
    return [igamc(2 ** (m - 1), 2 * n * (np.log(2) - apen) / 2)]


def serial(e, m=16):
    n = len(e)
    psi = [(2 ** mm / n) * np.sum(_pattern_counts(e, mm).astype(np.float64) ** 2) - n if mm > 0 else 0.0
           for mm in (m, m - 1, m - 2)]
    d1 = psi[0] - psi[1]
    d2 = psi[0] - 2 * psi[1] + psi[2]
    return [igamc(2 ** (m - 2), d1 / 2), igamc(2 ** (m - 3), d2 / 2)]


@njit(cache=True)
def _berlekamp_massey(s):
    n = len(s)
    c = np.zeros(n, dtype=np.uint8)
    b = np.zeros(n, dtype=np.uint8)
    c[0] = 1
    b[0] = 1
    L = 0
    m = -1
    for N in range(n):
        d = s[N]
        for i in range(1, L + 1):
            d ^= c[i] & s[N - i]
        if d:
            t = c.copy()
            for i in range(0, n - N + m):
                c[N - m + i] ^= b[i]
            if L <= N // 2:
                L = N + 1 - L
                m = N
                b = t
    return L


@njit(cache=True)
def _lin_complexities(e, M):
    N = len(e) // M
    out = np.empty(N, dtype=np.int64)
    for k in range(N):
        out[k] = _berlekamp_massey(e[k * M:(k + 1) * M])
    return out


def linear_complexity(e, M=500):
    L = _lin_complexities(e, M)
    mu = M / 2 + (9 + (-1) ** (M + 1)) / 36 - (M / 3 + 2 / 9) / 2 ** M
    T = (-1) ** M * (L - mu) + 2 / 9
    edges = [-np.inf, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, np.inf]
    v = np.histogram(T, bins=edges)[0]
    pi = np.array([0.010417, 0.03125, 0.125, 0.5, 0.25, 0.0625, 0.020833])
    N = len(L)
    return [igamc(3, np.sum((v - N * pi) ** 2 / (N * pi)) / 2)]


def _cycles(e):
    S = np.concatenate([[0], np.cumsum(2 * e.astype(np.int64) - 1), [0]])
    zeros = np.nonzero(S == 0)[0]
    return S, zeros


def random_excursions(e):
    S, zeros = _cycles(e)
    J = len(zeros) - 1
    if J < 500:
        return None
    out = []
    for x in (-4, -3, -2, -1, 1, 2, 3, 4):
        visits = np.add.reduceat((S == x).astype(np.int64), zeros[:-1])
        nu = np.array([np.sum(visits == k) for k in range(5)] + [np.sum(visits >= 5)])
        a = abs(x)
        pi = np.array([1 - 1 / (2 * a)] + [1 / (4 * a * a) * (1 - 1 / (2 * a)) ** (k - 1) for k in range(1, 5)]
                      + [1 / (2 * a) * (1 - 1 / (2 * a)) ** 4])
        out.append(igamc(5 / 2, np.sum((nu - J * pi) ** 2 / (J * pi)) / 2))
    return out


def random_excursions_variant(e):
    S, zeros = _cycles(e)
    J = len(zeros) - 1
    if J < 500:
        return None
    return [float(erfc(abs(np.sum(S == x) - J) / np.sqrt(2 * J * (4 * abs(x) - 2))))
            for x in list(range(-9, 0)) + list(range(1, 10))]


def run_all(e):
    w = _windows(e, 9)
    return {
        "Frequency": frequency(e), "BlockFrequency": block_frequency(e),
        "CumulativeSums": cumulative_sums(e), "Runs": runs(e), "LongestRun": longest_run(e),
        "Rank": matrix_rank(e), "FFT": dft(e), "NonOverlappingTemplate": non_overlapping_template(e, w),
        "OverlappingTemplate": overlapping_template(e, w), "Universal": universal(e),
        "ApproximateEntropy": approximate_entropy(e), "RandomExcursions": random_excursions(e),
        "RandomExcursionsVariant": random_excursions_variant(e), "Serial": serial(e),
        "LinearComplexity": linear_complexity(e),
    }


def main(n_seq=100):
    keys = batch_keys(n_seq, seed=99)
    per_test = {}
    for key in keys:
        kept, x = run_orbit(key_to_state(key), 2500, 1, SELF_W, NEIGH_W)
        e = stream_bits(x, N_BITS // 32)
        for name, ps in run_all(e).items():
            if ps is None:
                continue
            per_test.setdefault(name, []).append(ps)
    summary = {}
    for name, rows in per_test.items():
        P = np.array(rows)                      # (sequences, sub-tests)
        props = (P >= ALPHA).mean(axis=0)
        unif = []
        for col in P.T:
            hist = np.histogram(col, bins=10, range=(0, 1))[0]
            exp = len(col) / 10
            unif.append(igamc(9 / 2, np.sum((hist - exp) ** 2 / exp) / 2))
        lo = 0.99 - 3 * np.sqrt(0.99 * 0.01 / P.shape[0])
        summary[name] = {"sequences": int(P.shape[0]), "subtests": int(P.shape[1]),
                         "proportion_min": float(props.min()), "proportion_mean": float(props.mean()),
                         "subtests_below_proportion": int(np.sum(props < lo)),
                         "uniformity_p_min": float(min(unif)), "uniformity_p_median": float(np.median(unif)),
                         "subtests_below_uniformity": int(np.sum(np.array(unif) < 1e-4))}
    n = len(keys)
    summary["_acceptance"] = {"min_proportion": 0.99 - 3 * np.sqrt(0.99 * 0.01 / n),
                              "min_uniformity_p": 0.0001}
    with open("results/nist.json", "w") as f:
        json.dump(summary, f, indent=1)
    for k, v in summary.items():
        print(k, v)


if __name__ == "__main__":
    main()
