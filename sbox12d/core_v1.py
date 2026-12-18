"""ARCHIVED v1 generator (platform libm, BLAS ranking, x^7, unconstrained Stage 4); reproduces the first version of the article. The revised generator is sbox12d/gen.py.

Kept to time the first implementation against the portable generator (experiments/v2/cost_v1_v2.py).
"""
import numpy as np
from numba import njit

N_DIM = 12
N_ITER = 2500
N_OUT = 256
CLIP_LO = 1e-9
CLIP_HI = 1.0 - 1e-9
SELF_W = 0.9
NEIGH_W = 0.1 / 3.0
WEIGHTS = np.array([1.618, 2.414, 3.141, 4.236, 5.236, 6.283,
                    7.071, 8.124, 9.424, 10.17, 11.31, 12.56])
TWO_PI = 2.0 * np.pi
AES_POLY = 0x11B

# Design choice: one synchronous Rule-30 step on an 8-cell cyclic lattice,
# cell k has left neighbour bit k+1 and right neighbour bit k-1.
def _rule30(b):
    left = ((b >> 1) | (b << 7)) & 0xFF
    right = ((b << 1) | (b >> 7)) & 0xFF
    return left ^ (b | right)


def _rev8(b):
    return int(f"{b:08b}"[::-1], 2)


RULE30 = np.array([_rule30(b) for b in range(256)], dtype=np.int64)
REV8 = np.array([_rev8(b) for b in range(256)], dtype=np.int64)


# ---------------------------------------------------------------- chaos ----

@njit(cache=True)
def core_maps(x, F):
    """The 12 core maps f1..f12 evaluated on the current state (0-based)."""
    F[0] = 3.99 * x[0] * (1.0 - x[0])                                   # logistic
    F[1] = np.sin(np.pi * x[1]) / 2.0 + 0.5                              # sine
    v = 2.6 * x[2] - 2.4 * x[2] ** 3                                     # cubic
    F[2] = min(max(v, 0.0), 1.0)
    F[3] = 2.0 * x[3] if x[3] < 0.5 else 2.0 * (1.0 - x[3])             # tent
    F[4] = (np.cos(3.0 * np.arccos(2.0 * x[4] - 1.0)) + 1.0) / 2.0      # Chebyshev
    F[5] = (3.7 * x[5]) % 1.0                                            # beta-map
    F[6] = np.sqrt(abs(np.sin(np.pi * x[6])))                            # sine-sqrt
    F[7] = (x[7] + 0.1 - (0.5 / TWO_PI) * np.sin(TWO_PI * x[7])) % 1.0  # circle
    F[8] = RULE30[int(256.0 * x[8])] / 256.0                             # CA Rule 30
    mu = 3.7 + 0.29 * np.sin(TWO_PI * x[10])                             # coupled logistic
    F[9] = mu * x[9] * (1.0 - x[9])
    F[10] = (0.9 / (x[10] ** 2 + 0.15)) % 1.0                            # inverse-square
    F[11] = REV8[int(256.0 * x[11])] / 256.0                             # bit reversal


@njit(cache=True)
def lattice_step(x, F, xn, self_w, neigh_w):
    """G_i = self_w f_i + neigh_w (f_{i-1} + f_{i+1} + f_{i+6}), indices mod 12."""
    core_maps(x, F)
    for i in range(N_DIM):
        g = self_w * F[i] + neigh_w * (F[(i - 1) % N_DIM] + F[(i + 1) % N_DIM]
                                       + F[(i + 6) % N_DIM])
        xn[i] = min(max(g, CLIP_LO), CLIP_HI)


@njit(cache=True)
def run_orbit(x0, n_iter, n_keep, self_w, neigh_w):
    """Iterate n_iter times; return the last n_keep states and the final state."""
    x = x0.copy()
    xn = np.empty(N_DIM)
    F = np.empty(N_DIM)
    kept = np.empty((n_keep, N_DIM))
    for t in range(n_iter):
        lattice_step(x, F, xn, self_w, neigh_w)
        x[:] = xn
        k = t - (n_iter - n_keep)
        if k >= 0:
            kept[k] = x
    return kept, x


@njit(cache=True)
def scalar_output(x):
    s = 0.0
    for i in range(N_DIM):
        s += WEIGHTS[i] * x[i]
    return s % 1.0


# Design choice: the 512-bit key is split MSB-first into 8 chunks of 43 bits and
# 4 chunks of 42 bits (8*43 + 4*42 = 512); x_i(0) = (c_i + 0.5) / 2^bits_i.
CHUNK_BITS = (43,) * 8 + (42,) * 4


def key_to_state(key, schedule="split"):
    """schedule "split": direct bit split (loses the low bits of x9, x12);
    schedule "shake": SHAKE-256(key) -> 12 x 52-bit values, every key bit reaches every x_i."""
    assert len(key) == 64
    x = np.empty(N_DIM)
    if schedule == "shake":
        import hashlib
        h = hashlib.shake_256(key).digest(8 * N_DIM)
        for i in range(N_DIM):
            c = int.from_bytes(h[8 * i:8 * i + 8], "big") >> 12
            x[i] = (c + 0.5) / float(1 << 52)
        return x
    k = int.from_bytes(key, "big")
    shift = 512
    for i, nb in enumerate(CHUNK_BITS):
        shift -= nb
        c = (k >> shift) & ((1 << nb) - 1)
        x[i] = (c + 0.5) / float(1 << nb)
    return x


def sequence_from_key(key, self_w=SELF_W, neigh_w=NEIGH_W, schedule="split"):
    """s_k for the last 256 iterations, plus the final lattice state."""
    kept, x_final = run_orbit(key_to_state(key, schedule), N_ITER, N_OUT, self_w, neigh_w)
    s = (kept @ WEIGHTS) % 1.0
    return s, x_final


def base_permutation(s, mode="spec"):
    """P_base[pi_k] = k with pi = argsort(v).

    mode "spec":           v_k = floor(s_k 2^32) mod 256, stable sort
    mode "spec_quicksort": same v_k, NumPy default (non-stable) sort
    mode "full":           v_k = floor(s_k 2^32) without mod 256, stable sort
    """
    u32 = np.floor(s * 2.0 ** 32).astype(np.uint64)
    if mode == "spec":
        order = np.argsort(u32 % 256, kind="stable")
    elif mode == "spec_quicksort":
        order = np.argsort(u32 % 256)
    elif mode == "full":
        order = np.argsort(u32, kind="stable")
    elif mode == "doc":            # ranking by the real values: P = indices sorted by s
        return np.argsort(s, kind="stable").astype(np.int64)
    else:
        raise ValueError(mode)
    P = np.empty(N_OUT, dtype=np.int64)
    P[order] = np.arange(N_OUT)
    return P


# ---------------------------------------------------------------- GF(2^8) --

def gf_mul(a, b, poly=AES_POLY):
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & 0x100:
            a ^= poly
    return r


def gf_pow(a, d, poly=AES_POLY):
    r = 1
    for _ in range(d):
        r = gf_mul(r, a, poly)
    return r if a else 0


POW7 = np.array([gf_pow(x, 7) for x in range(256)], dtype=np.int64)


def aes_sbox():
    inv = [gf_pow(x, 254) for x in range(256)]
    out = []
    for b in inv:
        s = 0
        for i in range(8):
            bit = ((b >> i) ^ (b >> ((i + 4) % 8)) ^ (b >> ((i + 5) % 8))
                   ^ (b >> ((i + 6) % 8)) ^ (b >> ((i + 7) % 8)) ^ (0x63 >> i)) & 1
            s |= bit << i
        out.append(s)
    return np.array(out, dtype=np.int64)


# ------------------------------------------------------ chaos-driven SA ----

def _parity_signs():
    par = np.array([[bin(b & y).count("1") & 1 for y in range(256)]
                    for b in range(256)], dtype=np.int64)
    return 1 - 2 * par


SIGNS = _parity_signs()      # SIGNS[b, y] = (-1)^{b.y}
SIGNS32 = SIGNS.astype(np.int32)


@njit(cache=True)
def fwht_inplace(v):
    h = 1
    n = v.shape[0]
    while h < n:
        for i in range(0, n, 2 * h):
            for j in range(i, i + h):
                a = v[j]
                b = v[j + h]
                v[j] = a + b
                v[j + h] = a - b
        h *= 2


@njit(cache=True)
def walsh_matrix(S):
    """W[b, a] = sum_x (-1)^{b.S(x) xor a.x}."""
    W = np.empty((256, 256), dtype=np.int64)
    f = np.empty(256, dtype=np.int64)
    for b in range(256):
        for x in range(256):
            f[x] = SIGNS[b, S[x]]
        fwht_inplace(f)
        W[b] = f
    return W


@njit(cache=True)
def ddt_matrix(S):
    D = np.zeros((256, 256), dtype=np.int64)
    for a in range(256):
        for x in range(256):
            D[a, S[x] ^ S[x ^ a]] += 1
    return D


@njit(cache=True)
def _ddt_add(D, cnt, a, col, d):
    cnt[D[a, col]] -= 1
    D[a, col] += d
    cnt[D[a, col]] += 1


@njit(cache=True)
def ddt_swap(D, cnt, S, i, j):
    """Swap S[i], S[j] and update the DDT (rows a != 0) and its value histogram."""
    si = S[i]
    sj = S[j]
    for a in range(1, 256):
        ia = i ^ a
        ja = j ^ a
        if ia == j:
            continue
        _ddt_add(D, cnt, a, si ^ S[ia], -2)
        _ddt_add(D, cnt, a, sj ^ S[ja], -2)
        _ddt_add(D, cnt, a, sj ^ S[ia], 2)
        _ddt_add(D, cnt, a, si ^ S[ja], 2)
    S[i] = sj
    S[j] = si


@njit(cache=True)
def _top(cnt, start):
    v = min(start, 256)
    while cnt[v] == 0:
        v -= 1
    return v


@njit(cache=True)
def _penalty(wmax, threshold, inverted):
    if inverted:                       # cost exactly as written in the spec
        d = threshold - wmax
    else:                              # corrected sign
        d = wmax - threshold
    return d * d if d > 0 else 0


ALL_COMPONENTS = np.ones(256, dtype=np.int64)
COORDINATES_ONLY = np.array([1 if b and (b & (b - 1)) == 0 else 0 for b in range(256)], dtype=np.int64)


@njit(cache=True)
def cd_sa(S_init, x_state, self_w, neigh_w, T0, alpha, T_min, epoch, n_iters,
          threshold, inverted, du_weight, du_target, use_chaos, seed, comp_w=ALL_COMPONENTS):
    """Chaos-driven simulated annealing over bijective S-boxes.

    Cost = sum_{b=1..255} pen(max_a |W[b,a]|) + du_weight (DU - du_target)^2.
    With use_chaos, swap indices (i, j) and the Metropolis uniform r are taken
    from the continued lattice orbit (Design choice: U = floor(s 2^40),
    i = U mod 256, j = (U >> 8) mod 256, r = (U >> 16) / 2^24); otherwise
    from NumPy's PRNG seeded with `seed` (ablation baseline).
    """
    S = S_init.copy()
    W = walsh_matrix(S).astype(np.int32)      # int32 keeps W in L2 cache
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
        nl_cost += comp_w[b] * _penalty(wmax[b], threshold, inverted)
    cost = nl_cost + du_weight * (du - du_target) ** 2

    best_S = S.copy()
    best_cost = cost
    x = x_state.copy()
    xn = np.empty(N_DIM)
    F = np.empty(N_DIM)
    newmax = np.empty(256, dtype=np.int64)
    ub = np.empty(256, dtype=np.int32)
    va = np.empty(256, dtype=np.int32)
    if not use_chaos:
        np.random.seed(seed)
    T = T0
    accepted = 0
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
        if use_chaos:
            lattice_step(x, F, xn, self_w, neigh_w)
            x[:] = xn
            U = np.int64(scalar_output(x) * 1099511627776.0)   # 2^40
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
        for b in range(1, 256):
            u = SIGNS32[b, sj] - SIGNS32[b, si]
            ub[b] = u
            if u == 0 or comp_w[b] == 0:
                newmax[b] = wmax[b]
                continue
            m = np.int32(0)
            for a in range(256):
                val = np.int32(abs(W[b, a] + u * va[a]))
                if val > m:
                    m = val
            newmax[b] = m
            d_nl += comp_w[b] * (_penalty(m, threshold, inverted) - _penalty(wmax[b], threshold, inverted))
        ddt_swap(D, cnt, S, i, j)
        new_du = _top(cnt, du + 4)
        d_cost = d_nl + du_weight * ((new_du - du_target) ** 2 - (du - du_target) ** 2)
        if d_cost < 0 or r < np.exp(-d_cost / T):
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
            ddt_swap(D, cnt, S, i, j)      # swapping back restores S and the DDT
    return best_S, best_cost, accepted, trace


# ---------------------------------------------------------------- pipeline --

SA_DEFAULTS = dict(T0=100.0, alpha=0.97, T_min=0.3, epoch=5000, n_iters=300_000,
                   threshold=40, inverted=False, du_weight=1000, du_target=2)


def generate_sbox(key, perm_mode="spec", use_pow=True, use_sa=True, use_chaos=True,
                  seed=0, start=None, schedule="split", **sa_kw):
    """Full pipeline for one 512-bit key. Returns (S, info)."""
    s, x_final = sequence_from_key(key, schedule=schedule)
    if start is None:
        P = base_permutation(s, perm_mode)
        S0 = POW7[P] if use_pow else P
    else:
        S0 = np.asarray(start, dtype=np.int64)
    info = {}
    if not use_sa:
        return S0, info
    kw = dict(SA_DEFAULTS)
    kw.update(sa_kw)
    S, cost, acc, trace = cd_sa(S0, x_final, SELF_W, NEIGH_W, kw["T0"], kw["alpha"],
                                kw["T_min"], kw["epoch"], kw["n_iters"], kw["threshold"],
                                kw["inverted"], kw["du_weight"], kw["du_target"],
                                use_chaos, seed, kw.get("comp_w", ALL_COMPONENTS))
    info.update(cost=int(cost), accepted=int(acc), trace=trace, S0=S0)
    return S, info
