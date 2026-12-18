"""Batch statistics of the revised pipeline, selection of S-boxes I and II, stage contributions.

Selection rules (stated in the paper):
  S-box I : default (constrained) operating point, best under (vectorial NL, -DU, min coordinate NL,
            average coordinate NL, -boomerang uniformity), ties to the lower key index;
  S-box II: coordinate-weighted (unconstrained) operating point, best under (average coordinate NL,
            vectorial NL, -DU, min coordinate NL, -boomerang uniformity).
Writes results/v2/summary.json and results/v2/selected.json.
"""
import json
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from sbox12d import gen  # noqa: E402
from sbox12d.core import aes_sbox  # noqa: E402
from sbox12d.metrics import analyse, bct_matrix  # noqa: E402

FIELDS = ("nl_coord_avg", "nl_vectorial", "lp", "du", "dp", "sac_mean", "bic_nl_min", "bic_nl_avg", "bic_sac_mean",
          "bu", "transparency_order", "fixed_points", "opposite_fixed_points", "degree", "degree_min_component")


def stat(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "median": float(np.median(v))}


def bu_of(S):
    S = np.asarray(S, np.int64)
    Sinv = np.empty(256, np.int64)
    Sinv[S] = np.arange(256)
    return int(bct_matrix(S, Sinv)[1:, 1:].max())


def hist(v):
    return {str(k): int(c) for k, c in sorted(Counter(v).items())}


def op_stats(R, op):
    m = [r[op]["metrics"] for r in R]
    out = {f: stat([x[f] for x in m]) for f in FIELDS}
    out["nl_coord_min"] = stat([min(x["nl_coordinates"]) for x in m])
    out["nl_coord_min_hist"] = hist([min(x["nl_coordinates"]) for x in m])
    out["nl_vectorial_hist"] = hist([x["nl_vectorial"] for x in m])
    out["nl_coord_avg_hist"] = hist([x["nl_coord_avg"] for x in m])
    out["du_hist"] = hist([x["du"] for x in m])
    out["bu_hist"] = hist([x["bu"] for x in m])
    out["bijective"] = int(sum(x["bijective"] for x in m))
    out["distinct"] = len({tuple(r[op]["final"]) for r in R})
    out["n_admissible_c"] = stat([r[op]["n_admissible_c"] for r in R])
    out["no_admissible_c"] = int(sum(r[op]["note"] is not None for r in R))
    out["accepted4"] = stat([r[op]["accepted4"] for r in R])
    out["rejected_cap4"] = stat([r[op]["rejected_cap4"] for r in R])
    out["t_stage4"] = stat([r[op]["t_stage4"] for r in R])
    S = np.array([r[op]["final"] for r in R])
    idx = np.random.default_rng(0).choice(len(S), size=(2000, 2))
    d = [np.mean(S[i] != S[j]) for i, j in idx if i != j]
    out["pairwise_differing_positions_mean"] = float(np.mean(d))
    return out


def key_of(r, op, rule):
    x = r[op]["metrics"]
    mc = min(x["nl_coordinates"])
    if rule == "I":
        return (x["nl_vectorial"], -x["du"], mc, x["nl_coord_avg"], -x["bu"], -r["idx"])
    return (x["nl_coord_avg"], x["nl_vectorial"], -x["du"], mc, -x["bu"], -r["idx"])


def main():
    R = sorted((json.loads(line) for line in open(os.path.join(ROOT, "results/v2/batch.jsonl"))),
               key=lambda r: r["idx"])
    out = {"n": len(R)}
    out["P"] = {"nl_vectorial": stat([r["P_metrics"]["nl_vectorial"] for r in R]),
                "nl_coord_avg": stat([r["P_metrics"]["nl_coord_avg"] for r in R]),
                "du": stat([r["P_metrics"]["du"] for r in R])}
    out["stage3"] = {"nl_vectorial_hist": hist([r["S3_metrics"]["nl_vectorial"] for r in R]),
                     "nl_vectorial": stat([r["S3_metrics"]["nl_vectorial"] for r in R]),
                     "nl_coord_avg": stat([r["S3_metrics"]["nl_coord_avg"] for r in R]),
                     "du_hist": hist([r["S3_metrics"]["du"] for r in R]),
                     "bu": stat([bu_of(r["S3"]) for r in R]),
                     "t_stage3": stat([r["t_stage3"] for r in R]), "accepted3": stat([r["accepted3"] for r in R])}
    for op in ("constrained", "unconstrained"):
        out[op] = op_stats(R, op)
        d = [r[op]["metrics"]["nl_vectorial"] - r["S3_metrics"]["nl_vectorial"] for r in R]
        out[op]["nlv_change_vs_stage3_hist"] = hist(d)
        out[op]["du_change_vs_stage3_hist"] = hist([r[op]["metrics"]["du"] - r["S3_metrics"]["du"] for r in R])
    # paired comparison of the two operating points
    a = np.array([[r["constrained"]["metrics"]["nl_vectorial"], r["unconstrained"]["metrics"]["nl_vectorial"],
                   r["constrained"]["metrics"]["nl_coord_avg"], r["unconstrained"]["metrics"]["nl_coord_avg"],
                   min(r["constrained"]["metrics"]["nl_coordinates"]),
                   min(r["unconstrained"]["metrics"]["nl_coordinates"])] for r in R])
    out["paired_ops"] = {"nlv_constrained_higher": int(np.sum(a[:, 0] > a[:, 1])),
                         "nlv_equal": int(np.sum(a[:, 0] == a[:, 1])),
                         "avg_unconstrained_higher": int(np.sum(a[:, 3] > a[:, 2])),
                         "avg_equal": int(np.sum(a[:, 3] == a[:, 2])),
                         "mean_nlv_diff": float(np.mean(a[:, 0] - a[:, 1])),
                         "mean_avg_diff": float(np.mean(a[:, 3] - a[:, 2]))}
    best1 = max(R, key=lambda r: key_of(r, "constrained", "I"))
    best2 = max(R, key=lambda r: key_of(r, "unconstrained", "II"))
    sel = {}
    for tag, r, op in (("S-box I", best1, "constrained"), ("S-box II", best2, "unconstrained")):
        key = bytes.fromhex(r["key"])
        st = gen.pipeline(key, constrained=(op == "constrained"), return_all=True)
        assert st["final"].tolist() == r[op]["final"], f"{tag} not reproduced"
        stages = {}
        for name, S in (("P", st["P"]), ("Stage 3", st["S3"]), ("Stage 4a", st["S4a"]), ("final", st["final"])):
            m = analyse(S)
            stages[name] = {k: m[k] for k in ("nl_coordinates", "nl_coord_avg", "nl_vectorial", "du", "lp", "bu")}
        full = analyse(st["final"])
        full.pop("sac_matrix", None)
        sel[tag] = {"idx": r["idx"], "key": r["key"], "operating_point": op, "sbox": st["final"].tolist(),
                    "rows": st["rows"], "c": st["c"], "n_admissible_c": st["n_admissible_c"],
                    "metrics": full, "stages": stages}
        print(tag, "key idx", r["idx"], {k: full[k] for k in ("nl_coordinates", "nl_coord_avg", "nl_vectorial", "du",
                                                               "lp", "bu", "sac_mean", "bic_nl_min", "bic_nl_avg",
                                                               "transparency_order", "fixed_points")})
        print("   stages:", {k: (v["nl_vectorial"], v["nl_coord_avg"], v["du"]) for k, v in stages.items()},
              "rows", st["rows"], "c", st["c"])
    aes = analyse(aes_sbox())
    aes.pop("sac_matrix", None)
    sel["AES"] = {"metrics": aes, "sbox": aes_sbox().tolist()}
    json.dump(out, open(os.path.join(ROOT, "results/v2/summary.json"), "w"), indent=1)
    json.dump(sel, open(os.path.join(ROOT, "results/v2/selected.json"), "w"), indent=1, default=int)
    for op in ("constrained", "unconstrained"):
        o = out[op]
        print(op, "NLv", o["nl_vectorial_hist"], "avg", o["nl_coord_avg_hist"], "min coord", o["nl_coord_min_hist"],
              "DU", o["du_hist"], "BU", o["bu_hist"], "distinct", o["distinct"], "n_adm_c", o["n_admissible_c"],
              "no c", o["no_admissible_c"])
    print("stage 3 NLv", out["stage3"]["nl_vectorial_hist"], "DU", out["stage3"]["du_hist"])
    print("paired", out["paired_ops"])


if __name__ == "__main__":
    main()
