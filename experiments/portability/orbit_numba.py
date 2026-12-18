"""Same report as orbit_ref.py, computed by the production generator (sbox12d/core.py, Numba)."""
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from sbox12d import core  # noqa: E402

MOD61 = (1 << 31) - 1


@njit(cache=True)
def stream(x0, n_cont, self_w, neigh_w):
    x = x0.copy()
    xn = np.empty(12)
    F = np.empty(12)
    h = np.int64(0)
    cps = np.empty(n_cont // 100_000, dtype=np.int64)
    for t in range(1, n_cont + 1):
        core.lattice_step(x, F, xn, self_w, neigh_w)
        x[:] = xn
        U = np.int64(core.scalar_output(x) * 1099511627776.0)
        h = (h * 1000003 + U % MOD61) % MOD61          # h < 2^31, so no overflow
        if t % 100_000 == 0:
            cps[t // 100_000 - 1] = h
    return h, cps, x


def run(args):
    key_hex, n_cont = args
    key = bytes.fromhex(key_hex)
    kept, x = core.run_orbit(core.key_to_state(key, "shake"), core.N_ITER, core.N_OUT, core.SELF_W, core.NEIGH_W)
    s_blas = (kept @ core.WEIGHTS) % 1.0                       # as in the production code
    s_seq = np.array([core.scalar_output(k) for k in kept])    # fixed summation order
    P = core.base_permutation(s_blas, "doc")
    out = {"key": key_hex, "P": [int(v) for v in np.argsort(np.argsort(s_blas, kind="stable"), kind="stable")],
           "P_prod": P.tolist(), "x_final": [float(v).hex() for v in x],
           "s_hash": hashlib.sha256("".join(float(v).hex() for v in s_seq).encode()).hexdigest()[:16],
           "s_blas_equals_seq": bool(np.array_equal(s_blas, s_seq))}
    if n_cont:
        h, cps, xe = stream(x, n_cont, core.SELF_W, core.NEIGH_W)
        out.update(stream_hash=int(h), checkpoints=[int(c) for c in cps], x_end=[float(v).hex() for v in xe])
    return out


def main():
    keys = json.load(open(sys.argv[1]))
    n_stream = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    n_cont = int(sys.argv[4]) if len(sys.argv) > 4 else 2_000_000
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        res = list(ex.map(run, [(k, n_cont if i < n_stream else 0) for i, k in enumerate(keys)]))
    import platform
    json.dump({"meta": {"platform": platform.platform(), "impl": "numba-production"}, "results": res},
              open(sys.argv[2], "w"))
    print(len(res), "keys; BLAS sum == sequential sum for", sum(r["s_blas_equals_seq"] for r in res))


if __name__ == "__main__":
    main()
