"""Run the six quantum-attack tests on the proposed S-boxes, AES, x^7, random permutations and the batch."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sbox12d.core import POW7, aes_sbox  # noqa: E402
from sbox12d.pqc import pqc_report  # noqa: E402

BATCH_FILE = os.environ.get("BATCH_FILE", "results/nl_boost_sa_E300.json")


def job(args):
    name, S = args
    return name, pqc_report(np.array(S))


def summarise(reports):
    def col(t, k):
        return [r[t][k] for r in reports]
    inv = [r["T6"]["invariant_subspaces"] for r in reports]
    return {
        "n": len(reports),
        "component_ai_min": sorted(set(col("T3", "component_ai_min"))),
        "graph_ai": sorted(set(col("T3", "graph_ai"))),
        "quadratic_equations_max": max(col("T3", "quadratic_equations")),
        "univariate_terms_min": min(col("T3", "univariate_terms")),
        "univariate_terms_mean": float(np.mean(col("T3", "univariate_terms"))),
        "degree_min_component": sorted(set(col("T3", "degree_min_component"))),
        "absolute_indicator": {"mean": float(np.mean(col("T5", "absolute_indicator"))),
                               "min": min(col("T5", "absolute_indicator")), "max": max(col("T5", "absolute_indicator"))},
        "linear_structures_max": max(col("T5", "linear_structures")),
        "periods_max": max(col("T5", "periods")),
        "invariant_dim_ge2_max": max(sum(v[d]["with_invariant_coset"] for d in v if int(d) >= 2) for v in inv),
        "invariant_dim1_mean": float(np.mean([v[1]["with_invariant_coset"] for v in inv])),
        "fixed_points_mean": float(np.mean(col("T6", "fixed_points"))),
        "longest_cycle_mean": float(np.mean([max(r["T6"]["cycles"]) for r in reports])),
    }


def main():
    boxes = json.load(open("results/high_avg_nl_sboxes.json"))
    rng = np.random.default_rng(12345)
    singles = [("S-box I", boxes["S_H1"]["sbox"]), ("S-box II", boxes["S_H2"]["sbox"]),
               ("AES", aes_sbox().tolist()), ("x^7", POW7.tolist())]
    randoms = [(f"random_{i}", rng.permutation(256).tolist()) for i in range(20)]
    batch = [(f"batch_{i}", r["sbox_after_B"]) for i, r in
             enumerate(r for r in json.load(open(BATCH_FILE)) if r["config"] == "E_hybrid_w80")]
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        res = dict(ex.map(job, singles + randoms + batch))
    out = {name: res[name] for name, _ in singles}
    out["random_permutations"] = summarise([res[n] for n, _ in randoms])
    out["batch"] = summarise([res[n] for n, _ in batch])
    json.dump(out, open("results/pqc.json", "w"), indent=1, default=int)
    for name, _ in singles:
        r = out[name]
        inv = r["T6"]["invariant_subspaces"]
        print(f"\n== {name}")
        print(" T1", {k: r["T1"][k] for k in ("nl_coord_avg", "walsh_max_coordinates", "nl_vectorial", "walsh_max",
                                              "max_correlation", "fourier_sampling_peak", "quantum_linear_factor")})
        print(" T2", {k: r["T2"][k] for k in ("du", "dp", "entries_at_du", "quantum_differential_factor")})
        print(" T3", r["T3"])
        print(" T4", {k: round(v, 4) for k, v in r["T4"].items()})
        print(" T5", r["T5"])
        print(" T6", {k: r["T6"][k] for k in ("bijective", "fixed_points", "opposite_fixed_points")},
              "cycles", r["T6"]["cycles"], "invariant (subspaces with invariant coset / linear) by dim",
              {d: (v["with_invariant_coset"], v["linear_invariant"]) for d, v in inv.items()})
    print("\nrandom permutations:", out["random_permutations"])
    print("batch:", out["batch"])


if __name__ == "__main__":
    main()
