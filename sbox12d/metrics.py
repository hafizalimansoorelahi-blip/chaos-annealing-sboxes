"""Cryptographic criteria of an 8-bit S-box (bit 0 = least significant bit)."""
import numpy as np
from numba import njit

from .core import walsh_matrix, ddt_matrix, fwht_inplace


@njit(cache=True)
def bct_matrix(S, Sinv):
    """BCT[a, b] = #{x : Sinv(S(x) ^ b) ^ Sinv(S(x ^ a) ^ b) == a}."""
    B = np.zeros((256, 256), dtype=np.int64)
    for a in range(256):
        for b in range(256):
            c = 0
            for x in range(256):
                if Sinv[S[x] ^ b] ^ Sinv[S[x ^ a] ^ b] == a:
                    c += 1
            B[a, b] = c
    return B


def _bit(S, k):
    return (S >> k) & 1


def anf_degree(f):
    """Algebraic degree of a Boolean function given as a 0/1 truth table."""
    t = f.copy()
    h = 1
    while h < 256:
        for i in range(0, 256, 2 * h):
            t[i + h:i + 2 * h] ^= t[i:i + h]
        h *= 2
    monomials = np.nonzero(t)[0]
    return max((bin(m).count("1") for m in monomials), default=0)


def sac_matrix(S):
    """M[i, j] = Pr_x[ bit j of S(x) xor S(x ^ e_i) = 1 ]."""
    x = np.arange(256)
    M = np.empty((8, 8))
    for i in range(8):
        diff = S ^ S[x ^ (1 << i)]
        for j in range(8):
            M[i, j] = _bit(diff, j).mean()
    return M


def bic_sac(S):
    """Avalanche of f_j xor f_k for every output-bit pair, averaged over input bits."""
    x = np.arange(256)
    vals = []
    for j in range(8):
        for k in range(j + 1, 8):
            f = _bit(S, j) ^ _bit(S, k)
            vals.append(np.mean([(f ^ f[x ^ (1 << i)]).mean() for i in range(8)]))
    return np.array(vals)


def transparency_order(S):
    """Prouff (FSE 2005) transparency order."""
    x = np.arange(256)
    A = np.empty((8, 256))
    for j in range(8):
        f = 1 - 2 * _bit(S, j)
        A[j] = [np.sum(f * f[x ^ a]) for a in range(256)]
    best = -np.inf
    for beta in range(256):
        sgn = np.array([1 - 2 * ((beta >> j) & 1) for j in range(8)])
        tot = np.abs(sgn @ A[:, 1:]).sum()
        val = abs(8 - 2 * bin(beta).count("1")) - tot / (2 ** 16 - 2 ** 8)
        best = max(best, val)
    return best


def cycles(S):
    seen = np.zeros(256, bool)
    lens = []
    for s in range(256):
        if not seen[s]:
            n, x = 0, s
            while not seen[x]:
                seen[x] = True
                x = S[x]
                n += 1
            lens.append(n)
    return sorted(lens, reverse=True)


def analyse(S, full=True):
    """Return a dict with every criterion reported in the paper."""
    S = np.asarray(S, dtype=np.int64)
    out = {"bijective": bool(len(set(S.tolist())) == 256)}
    W = walsh_matrix(S)
    wmax = np.abs(W[1:]).max(axis=1)                 # components b = 1..255
    nl = 128 - wmax // 2
    coord = [int(nl[(1 << k) - 1]) for k in range(8)]
    out.update(
        nl_coordinates=coord,
        nl_coord_min=min(coord), nl_coord_avg=float(np.mean(coord)), nl_coord_max=max(coord),
        nl_vectorial=int(nl.min()), nl_component_max=int(nl.max()),
        lp=float((128 - nl.min()) / 256),
    )
    bic_nl = [int(nl[((1 << j) | (1 << k)) - 1]) for j in range(8) for k in range(j + 1, 8)]
    out.update(bic_nl_min=min(bic_nl), bic_nl_avg=float(np.mean(bic_nl)), bic_nl_max=max(bic_nl))
    D = ddt_matrix(S)
    du = int(D[1:].max())
    vals, counts = np.unique(D[1:], return_counts=True)
    out.update(du=du, dp=du / 256, diff_spectrum={int(v): int(c) for v, c in zip(vals, counts)})
    M = sac_matrix(S)
    out.update(sac_mean=float(M.mean()), sac_min=float(M.min()), sac_max=float(M.max()),
               sac_std=float(M.std()), sac_matrix=M.round(4).tolist())
    bs = bic_sac(S)
    out.update(bic_sac_mean=float(bs.mean()), bic_sac_min=float(bs.min()), bic_sac_max=float(bs.max()))
    out["fixed_points"] = int(np.sum(S == np.arange(256)))
    out["opposite_fixed_points"] = int(np.sum(S == (np.arange(256) ^ 0xFF)))
    out["cycle_lengths"] = cycles(S)
    if full:
        Sinv = np.empty(256, np.int64)
        Sinv[S] = np.arange(256)
        B = bct_matrix(S, Sinv)
        out["bu"] = int(B[1:, 1:].max())
        degs = [anf_degree(_bit(S, k).astype(np.uint8)) for k in range(8)]
        comp_degs = [anf_degree((np.array([bin(b & s).count("1") & 1 for s in S], np.uint8)))
                     for b in range(1, 256)]
        out.update(degree_coordinates=degs, degree=max(degs), degree_min_component=min(comp_degs))
        out["transparency_order"] = float(transparency_order(S))
    return out
