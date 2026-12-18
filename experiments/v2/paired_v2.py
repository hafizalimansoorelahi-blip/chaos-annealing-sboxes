"""Paired statistics for the revised ablations.

Orbit-source ablation (results/v2/ablation_sboxes.jsonl): the same keys for all six sources, so keys are
blocks. Friedman test across the sources, then Wilcoxon signed-rank tests (zero_method="zsplit") of the
proposed lattice against each other source with Holm correction, and a 95% percentile bootstrap interval
(10 000 resamples of the keys, seed 1) of the mean paired difference. Equivalence is declared when the
whole interval lies inside the margin fixed before the analysis: +-1 for the vectorial NL (half its step
of 2) and +-0.25 for the average coordinate NL (one step).

Power-map ablation (results/v2/x7_ablation.jsonl against the constrained batch, keys 0..99): Wilcoxon
signed-rank test and bootstrap interval of the mean difference (with x^7 minus without), same margins.
Writes results/v2/paired_v2.json.
"""
import collections
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MARGIN = {"NLv Stage 3": 1.0, "NLv final": 1.0, "avg coord NL": 0.25, "min coord NL": 1.0, "BU": None, "DU": None}


def boot_ci(d, rng, n=10_000):
    idx = rng.integers(0, d.size, size=(n, d.size))
    m = d[idx].mean(axis=1)
    return [float(v) for v in np.percentile(m, [2.5, 97.5])]


def wilcoxon_p(d):
    if np.all(d == 0):
        return 1.0
    return float(stats.wilcoxon(d, zero_method="zsplit").pvalue)


def holm(ps):
    m = len(ps)
    order = np.argsort(ps)
    out, run = [None] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        out[i] = run
    return out


def ablation(rng):
    rows = [json.loads(line) for line in open(os.path.join(ROOT, "results/v2/ablation_sboxes.jsonl"))]
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["variant"]][r["key"]] = r
    variants = list(by)
    keys = sorted(set.intersection(*[set(v) for v in by.values()]))
    prop = next(v for v in variants if "paper" in v)
    f = {"NLv Stage 3": lambda r: r["stage3"]["nl_vectorial"], "NLv final": lambda r: r["nl_vectorial"],
         "avg coord NL": lambda r: r["nl_coord_avg"], "min coord NL": lambda r: r["nl_coord_min"],
         "BU": lambda r: r["bu"], "DU": lambda r: r["du"]}
    out = {"keys": len(keys), "variants": variants, "means": {}, "tests": {}}
    for v in variants:
        out["means"][v] = {name: float(np.mean([g(by[v][k]) for k in keys])) for name, g in f.items()}
        out["means"][v]["seconds_stage3"] = float(np.mean([by[v][k]["t_stage3"] for k in keys]))
    for name, g in f.items():
        M = np.array([[g(by[v][k]) for v in variants] for k in keys], float)
        fr = float(stats.friedmanchisquare(*M.T).pvalue) if np.ptp(M) > 0 else 1.0
        ip = variants.index(prop)
        comps = []
        for j, v in enumerate(variants):
            if j == ip:
                continue
            d = M[:, ip] - M[:, j]
            comps.append({"other": v, "mean_diff": float(d.mean()), "ci95": boot_ci(d, rng), "wilcoxon_p": wilcoxon_p(d)})
        for c, h in zip(comps, holm([c["wilcoxon_p"] for c in comps])):
            c["holm_p"] = h
            if MARGIN[name] is not None:
                c["equivalent_within_margin"] = bool(-MARGIN[name] < c["ci95"][0] and c["ci95"][1] < MARGIN[name])
        out["tests"][name] = {"friedman_p": fr, "margin": MARGIN[name], "proposed_vs": comps}
        print(f"{name:13s} Friedman p={fr:.3f}", "; ".join(
            f"{c['other'][:14]} d={c['mean_diff']:+.2f} [{c['ci95'][0]:+.2f},{c['ci95'][1]:+.2f}] "
            f"holm={c['holm_p']:.2f}" for c in comps))
    return out


def power_map(rng):
    X = {r["idx"]: r for r in map(json.loads, open(os.path.join(ROOT, "results/v2/x7_ablation.jsonl")))}
    B = {r["idx"]: r for r in map(json.loads, open(os.path.join(ROOT, "results/v2/batch.jsonl"))) if r["idx"] in X}
    idx = sorted(set(X) & set(B))
    f = {"NLv Stage 3": (lambda r: r["S3_metrics"]["nl_vectorial"], lambda r: r["S3_metrics"]["nl_vectorial"]),
         "NLv final": (lambda r: r["metrics"]["nl_vectorial"], lambda r: r["constrained"]["metrics"]["nl_vectorial"]),
         "avg coord NL": (lambda r: r["metrics"]["nl_coord_avg"],
                          lambda r: r["constrained"]["metrics"]["nl_coord_avg"]),
         "min coord NL": (lambda r: r["metrics"]["nl_coord_min"],
                          lambda r: r["constrained"]["metrics"]["nl_coord_min"]),
         "BU": (lambda r: r["metrics"]["bu"], lambda r: r["constrained"]["metrics"]["bu"]),
         "DU": (lambda r: r["metrics"]["du"], lambda r: r["constrained"]["metrics"]["du"])}
    out = {"keys": len(idx), "tests": {},
           "S0_degree_with_x7": sorted({X[i]["S0_metrics"]["degree"] for i in idx}),
           "S0_nlv_with_x7_mean": float(np.mean([X[i]["S0_metrics"]["nl_vectorial"] for i in idx])),
           "S0_nlv_without_x7_mean": float(np.mean([B[i]["P_metrics"]["nl_vectorial"] for i in idx]))}
    for name, (gx, gb) in f.items():
        a = np.array([gx(X[i]) for i in idx], float)
        b = np.array([gb(B[i]) for i in idx], float)
        d = a - b
        r = {"with_x7_mean": float(a.mean()), "without_x7_mean": float(b.mean()), "mean_diff": float(d.mean()),
             "ci95": boot_ci(d, rng), "wilcoxon_p": wilcoxon_p(d), "margin": MARGIN[name]}
        if MARGIN[name] is not None:
            r["equivalent_within_margin"] = bool(-MARGIN[name] < r["ci95"][0] and r["ci95"][1] < MARGIN[name])
        out["tests"][name] = r
        print(f"x7 {name:13s} with {a.mean():.3f} without {b.mean():.3f} d={d.mean():+.3f} "
              f"[{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}] p={r['wilcoxon_p']:.3f}")
    return out


def main():
    res = {}
    for name, fn in (("power_map", power_map), ("ablation", ablation)):
        try:
            res[name] = fn(np.random.default_rng(1))
        except FileNotFoundError as e:
            print("skipped", name, e)
    json.dump(res, open(os.path.join(ROOT, "results/v2/paired_v2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
