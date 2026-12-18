"""Maps of the generalized lattices and the Gram-Schmidt step of the Lyapunov computation, shared by the coupling
sweep (experiments/ablation_coupling.py, Fig. 4a-b) and the generator-level test (experiments/v2/weak_keys.py).
fmap, dmap and key_state are copied unchanged from the ablation code of the first version; gram_schmidt and LOG_FLOOR
from the first dynamics code. fmap uses the library sine and cosine: it serves the Lyapunov spectra, not the generator.
"""
import hashlib
import os
import sys

import numpy as np
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sbox12d.core import REV8, RULE30, TWO_PI  # noqa: E402

LOG_FLOOR = np.log(1e-300)        # an exponent near this value is reported as -inf


@njit(cache=True)
def fmap(mid, x, i, d):
    v = x[i]
    if mid == 0:
        return 3.99 * v * (1.0 - v)
    if mid == 1:
        return np.sin(np.pi * v) / 2.0 + 0.5
    if mid == 2:
        return min(max(2.6 * v - 2.4 * v ** 3, 0.0), 1.0)
    if mid == 3:
        return 2.0 * v if v < 0.5 else 2.0 * (1.0 - v)
    if mid == 4:
        return (np.cos(3.0 * np.arccos(2.0 * v - 1.0)) + 1.0) / 2.0
    if mid == 5:
        return (3.7 * v) % 1.0
    if mid == 6:
        return np.sqrt(abs(np.sin(np.pi * v)))
    if mid == 7:
        return (v + 0.1 - (0.5 / TWO_PI) * np.sin(TWO_PI * v)) % 1.0
    if mid == 8:
        return RULE30[int(256.0 * v)] / 256.0
    if mid == 9:
        mu = 3.7 + 0.29 * np.sin(TWO_PI * x[(i + 1) % d])
        return mu * v * (1.0 - v)
    if mid == 10:
        return (0.9 / (v ** 2 + 0.15)) % 1.0
    return REV8[int(256.0 * v)] / 256.0


@njit(cache=True)
def dmap(mid, x, i, d, row):
    """row[k] = d f_i / d x_k (almost everywhere)."""
    row[:] = 0.0
    v = x[i]
    if mid == 0:
        row[i] = 3.99 * (1.0 - 2.0 * v)
    elif mid == 1:
        row[i] = 0.5 * np.pi * np.cos(np.pi * v)
    elif mid == 2:
        w = 2.6 * v - 2.4 * v ** 3
        row[i] = 2.6 - 7.2 * v ** 2 if 0.0 < w < 1.0 else 0.0
    elif mid == 3:
        row[i] = 2.0 if v < 0.5 else -2.0
    elif mid == 4:
        row[i] = 12.0 * (2.0 * v - 1.0) ** 2 - 3.0
    elif mid == 5:
        row[i] = 3.7
    elif mid == 6:
        row[i] = np.pi * np.cos(np.pi * v) / (2.0 * np.sqrt(np.sin(np.pi * v)))
    elif mid == 7:
        row[i] = 1.0 - 0.5 * np.cos(TWO_PI * v)
    elif mid == 9:
        p = (i + 1) % d
        mu = 3.7 + 0.29 * np.sin(TWO_PI * x[p])
        row[i] = mu * (1.0 - 2.0 * v)
        row[p] += 0.29 * TWO_PI * np.cos(TWO_PI * x[p]) * v * (1.0 - v)
    elif mid == 10:
        row[i] = -1.8 * v / (v ** 2 + 0.15) ** 2


def key_state(key, d):
    h = hashlib.shake_256(key).digest(8 * d)
    return np.array([((int.from_bytes(h[8 * i:8 * i + 8], "big") >> 12) + 0.5) / float(1 << 52) for i in range(d)])


@njit(cache=True)
def gram_schmidt(Z, Q, logs):
    """Modified Gram-Schmidt on the columns of Z; accumulates log norms."""
    n = Z.shape[0]
    for c in range(n):
        v = Z[:, c].copy()
        for p in range(c):
            v -= np.dot(Q[:, p], v) * Q[:, p]
        nv = np.sqrt(np.dot(v, v))
        if nv < 1e-300:            # direction annihilated this step (locally constant or clipped branch)
            logs[c] += LOG_FLOOR   # bounded, so a single event does not pin the exponent at -inf
            v[:] = 0.0
            v[c] = 1.0
            for p in range(c):
                v -= np.dot(Q[:, p], v) * Q[:, p]
            nv = np.sqrt(np.dot(v, v))
        else:
            logs[c] += np.log(nv)
        Q[:, c] = v / nv
