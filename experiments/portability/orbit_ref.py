"""Pure-Python (standard library only) reference of the lattice orbit, for the cross-platform test.

Runs on any Python 3 without NumPy/Numba. For each key it reports
  - the ranking permutation P of the last 256 scalar outputs (Stage 2 input),
  - the lattice state after the 2500 generation steps (hex of the doubles),
  - a rolling hash of the swap stream U_t = floor(2^40 s_t) over N_CONT further steps,
    which drives the annealing stages, with checkpoints every 100 000 steps.
MATH = "libm" uses the platform's sin/cos/arccos (the original generator);
MATH = "portable" uses sbox12d/pmath.py (basic IEEE-754 operations only; standard library only).
Usage: python orbit_ref.py keys.json out.json [libm|portable] [n_stream_keys] [n_cont]
"""
import hashlib
import json
import math
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

N, N_ITER, N_OUT = 12, 2500, 256
CLIP_LO, CLIP_HI = 1e-9, 1.0 - 1e-9
SELF_W, NEIGH_W = 0.9, 0.1 / 3.0
WEIGHTS = (1.618, 2.414, 3.141, 4.236, 5.236, 6.283, 7.071, 8.124, 9.424, 10.17, 11.31, 12.56)
TWO_PI = 2.0 * math.pi
MOD61 = (1 << 31) - 1


def _rule30(b):
    left = ((b >> 1) | (b << 7)) & 0xFF
    right = ((b << 1) | (b >> 7)) & 0xFF
    return left ^ (b | right)


RULE30 = [_rule30(b) for b in range(256)]
REV8 = [int(f"{b:08b}"[::-1], 2) for b in range(256)]


def maps_libm(x):
    F = [0.0] * N
    F[0] = 3.99 * x[0] * (1.0 - x[0])
    F[1] = math.sin(math.pi * x[1]) / 2.0 + 0.5
    v = 2.6 * x[2] - 2.4 * (x[2] * x[2] * x[2])
    F[2] = min(max(v, 0.0), 1.0)
    F[3] = 2.0 * x[3] if x[3] < 0.5 else 2.0 * (1.0 - x[3])
    F[4] = (math.cos(3.0 * math.acos(2.0 * x[4] - 1.0)) + 1.0) / 2.0
    F[5] = (3.7 * x[5]) % 1.0
    F[6] = math.sqrt(abs(math.sin(math.pi * x[6])))
    F[7] = (x[7] + 0.1 - (0.5 / TWO_PI) * math.sin(TWO_PI * x[7])) % 1.0
    F[8] = RULE30[int(256.0 * x[8])] / 256.0
    mu = 3.7 + 0.29 * math.sin(TWO_PI * x[10])
    F[9] = mu * x[9] * (1.0 - x[9])
    F[10] = (0.9 / (x[10] * x[10] + 0.15)) % 1.0
    F[11] = REV8[int(256.0 * x[11])] / 256.0
    return F


def get_maps(kind):
    if kind == "libm":
        return maps_libm
    try:
        from sbox12d import pmath
    except ImportError:
        import pmath
    return pmath.maps_portable


def step(x, maps):
    F = maps(x)
    out = [0.0] * N
    for i in range(N):
        g = SELF_W * F[i] + NEIGH_W * (F[(i - 1) % N] + F[(i + 1) % N] + F[(i + 6) % N])
        out[i] = min(max(g, CLIP_LO), CLIP_HI)
    return out


def scalar(x):
    s = 0.0
    for i in range(N):
        s += WEIGHTS[i] * x[i]
    return s % 1.0


def key_state(key):
    h = hashlib.shake_256(key).digest(8 * N)
    return [((int.from_bytes(h[8 * i:8 * i + 8], "big") >> 12) + 0.5) / float(1 << 52) for i in range(N)]


def run(args):
    key_hex, kind, n_cont = args
    maps = get_maps(kind)
    x = key_state(bytes.fromhex(key_hex))
    s = []
    for t in range(N_ITER):
        x = step(x, maps)
        if t >= N_ITER - N_OUT:
            s.append(scalar(x))
    order = sorted(range(N_OUT), key=lambda k: s[k])      # stable, ties keep index order
    P = [0] * N_OUT
    for rank, k in enumerate(order):
        P[k] = rank
    out = {"key": key_hex, "P": P, "x_final": [v.hex() for v in x],
           "s_hash": hashlib.sha256("".join(v.hex() for v in s).encode()).hexdigest()[:16]}
    if n_cont:
        h, checkpoints = 0, []
        for t in range(1, n_cont + 1):
            x = step(x, maps)
            U = int(scalar(x) * 1099511627776.0)
            h = (h * 1000003 + U % MOD61) % MOD61
            if t % 100_000 == 0:
                checkpoints.append(h)
        out.update(stream_hash=h, checkpoints=checkpoints, x_end=[v.hex() for v in x])
    return out


def main():
    keys = json.load(open(sys.argv[1]))
    kind = sys.argv[3] if len(sys.argv) > 3 else "libm"
    n_stream = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    n_cont = int(sys.argv[5]) if len(sys.argv) > 5 else 2_000_000
    tasks = [(k, kind, n_cont if i < n_stream else 0) for i, k in enumerate(keys)]
    with Pool(os.cpu_count()) as pool:
        res = pool.map(run, tasks, chunksize=1)
    import platform
    meta = {"platform": platform.platform(), "python": sys.version.split()[0], "math": kind}
    json.dump({"meta": meta, "results": res}, open(sys.argv[2], "w"))
    print(meta, len(res), "keys")


if __name__ == "__main__":
    main()
