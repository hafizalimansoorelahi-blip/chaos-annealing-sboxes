"""Same report as orbit_ref.py, computed by the revised generator (sbox12d/gen.py, Numba).
Usage: python orbit_v2_numba.py keys.json out.json [n_stream_keys] [n_cont]"""
import hashlib
import json
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from sbox12d import gen  # noqa: E402
from sbox12d.core import N_ITER, N_OUT, NEIGH_W, SELF_W  # noqa: E402

MOD61 = (1 << 31) - 1


@njit(cache=True)
def stream(x0, n_cont, self_w, neigh_w):
    x = x0.copy()
    xn = np.empty(12)
    F = np.empty(12)
    h = np.int64(0)
    cps = np.empty(n_cont // 100_000, dtype=np.int64)
    for t in range(1, n_cont + 1):
        gen.lattice_step(x, F, xn, self_w, neigh_w)
        x[:] = xn
        U = np.int64(gen.scalar_output(x) * 1099511627776.0)
        h = (h * 1000003 + U % MOD61) % MOD61
        if t % 100_000 == 0:
            cps[t // 100_000 - 1] = h
    return h, cps, x


def run(args):
    key_hex, n_cont = args
    s, x = gen.run_orbit(gen.key_to_state(bytes.fromhex(key_hex)), N_ITER, N_OUT, SELF_W, NEIGH_W)
    out = {"key": key_hex, "P": [int(v) for v in np.argsort(gen.ranking(s), kind="stable")], "x_final": [float(v).hex() for v in x],
           "s_hash": hashlib.sha256("".join(float(v).hex() for v in s).encode()).hexdigest()[:16]}
    if n_cont:
        h, cps, xe = stream(x, n_cont, SELF_W, NEIGH_W)
        out.update(stream_hash=int(h), checkpoints=[int(c) for c in cps], x_end=[float(v).hex() for v in xe])
    return out


def main():
    keys = json.load(open(sys.argv[1]))
    n_stream = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    n_cont = int(sys.argv[4]) if len(sys.argv) > 4 else 2_000_000
    with ProcessPoolExecutor(int(os.environ.get("NPROC", os.cpu_count()))) as ex:
        res = list(ex.map(run, [(k, n_cont if i < n_stream else 0) for i, k in enumerate(keys)]))
    json.dump({"meta": {"platform": platform.platform(), "impl": "numba-gen-v2", "math": "portable"},
               "results": res}, open(sys.argv[2], "w"))
    print(len(res), "keys")


if __name__ == "__main__":
    main()
