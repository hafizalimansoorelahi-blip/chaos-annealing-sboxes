"""Sanity checks of the v2 generator: Numba maps == pure-Python maps, accuracy of the portable
functions, determinism and timing of one full pipeline run."""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from sbox12d import gen, pmath  # noqa: E402
from sbox12d.metrics import analyse  # noqa: E402

rng = np.random.default_rng(5)
F = np.empty(12)
bad = 0
for _ in range(20000):
    x = rng.random(12)
    gen.core_maps(x, F)
    if [float(v).hex() for v in F] != [float(v).hex() for v in pmath.maps_portable(list(x))]:
        bad += 1
print("map mismatches Numba vs pure Python (20000 random states):", bad)
t = rng.random(20000) * 2
print("max |sinpi(t) - sin(pi t)| over [0,2):", max(abs(pmath.sinpi(float(v)) - np.sin(np.pi * v)) for v in t))
z = -rng.random(20000) * 50
print("max relative error of exp_neg on [-50,0]:", max(abs(pmath.exp_neg(float(v)) / np.exp(v) - 1) for v in z))
print("exp_neg(0) =", pmath.exp_neg(0.0), " exp_neg(-745) =", pmath.exp_neg(-745.0), " libm:", np.exp(-745.0))
y = rng.random(20000)
print("max |chebyshev3 - (cos(3 arccos(2x-1))+1)/2|:",
      max(abs(pmath.chebyshev3(float(v)) - (np.cos(3 * np.arccos(2 * v - 1)) + 1) / 2) for v in y))

keys = json.load(open(os.path.join(ROOT, "experiments/portability/keys300.json")))
for constrained in (True, False):
    t0 = time.time()
    r = gen.pipeline(bytes.fromhex(keys[0]), constrained=constrained, return_all=True)
    t1 = time.time()
    r2 = gen.pipeline(bytes.fromhex(keys[0]), constrained=constrained, return_all=True)
    t2 = time.time()
    print(f"constrained={constrained}: first run {t1 - t0:.1f}s (incl. compile), second {t2 - t1:.1f}s,"
          f" deterministic: {np.array_equal(r['final'], r2['final'])}")
    for st in ("P", "S3", "S4a", "final"):
        m = analyse(r[st], full=False)
        print("  ", st, "NLv", m["nl_vectorial"], "coords", m["nl_coordinates"], "avg", m["nl_coord_avg"],
              "DU", m["du"])
    print("  ", {k: r[k] for k in ("rows", "c", "fixed_after_c", "accepted3", "accepted4", "rejected_cap4",
                                   "n_admissible_c")})
