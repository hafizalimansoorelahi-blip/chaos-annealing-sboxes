"""S-box properties relevant to known quantum attacks, for the revised S-boxes, AES, x^7, random
permutations and both 300-key operating points. Same test code as experiments/pqc_run.py."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from experiments.pqc_run import job, summarise  # noqa: E402
from sbox12d.core import POW7, aes_sbox  # noqa: E402


def main():
    sel = json.load(open(os.path.join(ROOT, "results/v2/selected.json")))
    R = sorted((json.loads(line) for line in open(os.path.join(ROOT, "results/v2/batch.jsonl"))),
               key=lambda r: r["idx"])
    rng = np.random.default_rng(12345)
    singles = [("S-box I", sel["S-box I"]["sbox"]), ("S-box II", sel["S-box II"]["sbox"]),
               ("AES", aes_sbox().tolist()), ("x^7", POW7.tolist())]
    randoms = [(f"random_{i}", rng.permutation(256).tolist()) for i in range(20)]
    con = [(f"con_{r['idx']}", r["constrained"]["final"]) for r in R]
    unc = [(f"unc_{r['idx']}", r["unconstrained"]["final"]) for r in R]
    with ProcessPoolExecutor(int(os.environ.get("NPROC", os.cpu_count()))) as ex:
        res = dict(ex.map(job, singles + randoms + con + unc, chunksize=4))
    out = {name: res[name] for name, _ in singles}
    out["random_permutations"] = summarise([res[n] for n, _ in randoms])
    out["batch_constrained"] = summarise([res[n] for n, _ in con])
    out["batch_unconstrained"] = summarise([res[n] for n, _ in unc])
    json.dump(out, open(os.path.join(ROOT, "results/v2/pqc_v2.json"), "w"), indent=1, default=int)
    for name, _ in singles:
        r = out[name]
        inv = r["T6"]["invariant_subspaces"]
        print(f"\n== {name}")
        print(" T1", {k: r["T1"][k] for k in ("nl_coord_avg", "nl_vectorial", "walsh_max", "max_correlation",
                                              "quantum_linear_factor")})
        print(" T2", {k: r["T2"][k] for k in ("du", "dp", "entries_at_du", "quantum_differential_factor")})
        print(" T3", r["T3"])
        print(" T5", r["T5"])
        print(" T6", {k: r["T6"][k] for k in ("fixed_points", "opposite_fixed_points")}, "cycles", r["T6"]["cycles"],
              {d: (v["with_invariant_coset"], v["linear_invariant"]) for d, v in inv.items()})
    for k in ("random_permutations", "batch_constrained", "batch_unconstrained"):
        print(k, out[k])


if __name__ == "__main__":
    main()
