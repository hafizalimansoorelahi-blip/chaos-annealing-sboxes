"""Why the revised generator is slower than the first one: time the Stage-3 annealing of the first implementation
(library sine/exp, sbox12d/core_v1.py) and of the portable generator (sbox12d/gen.py) on the same key, the same
processor and the same number of proposals, and time the lattice step alone in both.
Usage: cost_v1_v2.py [logical_cpu] [n_proposals]; writes results/v2/cost_v1_v2.json."""
import ctypes
import json
import os
import platform
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from sbox12d import core_v1, gen  # noqa: E402
from sbox12d.core import ALL_COMPONENTS, N_ITER, N_OUT, NEIGH_W, SELF_W  # noqa: E402

cpu = int(sys.argv[1]) if len(sys.argv) > 1 else 13
n = int(sys.argv[2]) if len(sys.argv) > 2 else 200_000
if platform.system() == "Windows":
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    assert k32.SetProcessAffinityMask(k32.GetCurrentProcess(), 1 << cpu)

KEYS = json.load(open(os.path.join(ROOT, "experiments/portability/keys300.json")))
key = bytes.fromhex(KEYS[0])
s, x = gen.run_orbit(gen.key_to_state(key), N_ITER, N_OUT, SELF_W, NEIGH_W)
P = gen.ranking(s)
c3 = gen.STAGE3


def run_v2(m):
    return gen.cd_sa(np.asarray(P, np.int64), x.copy(), SELF_W, NEIGH_W, c3["T0"], c3["alpha"], c3["T_min"],
                     c3["epoch"], m, c3["threshold"], c3["du_weight"], c3["du_target"], ALL_COMPONENTS, 256, 256)


def run_v1(m):
    return core_v1.cd_sa(np.asarray(P, np.int64), x.copy(), SELF_W, NEIGH_W, c3["T0"], c3["alpha"], c3["T_min"],
                         c3["epoch"], m, c3["threshold"], False, c3["du_weight"], c3["du_target"], True, 0,
                         ALL_COMPONENTS)


def steps(mod, m):
    xx, F, xn = x.copy(), np.empty(12), np.empty(12)
    t = time.perf_counter()
    for _ in range(m):
        mod.lattice_step(xx, F, xn, SELF_W, NEIGH_W)
        xx[:] = xn
    return time.perf_counter() - t


out = {"cpu": cpu, "proposals": n}
for name, f in (("v1 (library functions)", run_v1), ("v2 (portable)", run_v2)):
    f(1000)                                            # compile
    t = time.perf_counter()
    f(n)
    out[name] = {"seconds": time.perf_counter() - t}
    out[name]["microseconds_per_proposal"] = out[name]["seconds"] / n * 1e6
    print(name, out[name], flush=True)
# lattice step alone, called from Python through the jitted function (overhead included, same for both)
for name, mod in (("v1 (library functions)", core_v1), ("v2 (portable)", gen)):
    steps(mod, 10)
    out[name]["lattice_step_python_loop_us"] = steps(mod, 100_000) / 100_000 * 1e6
    print(name, "lattice step", out[name]["lattice_step_python_loop_us"], flush=True)
json.dump(out, open(os.path.join(ROOT, "results/v2/cost_v1_v2.json"), "w"), indent=1)
