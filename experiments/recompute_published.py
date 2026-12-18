"""Recompute every criterion of published S-boxes (tables extracted from open-access papers) with our code.

The reported values below are those printed in Table 10 of the manuscript; agreement on the average
coordinate NL confirms that a table was transcribed correctly.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sbox12d.pqc import pqc_report  # noqa: E402
from sbox12d.metrics import analyse  # noqa: E402

PUBLISHED = {   # file -> (label, reported avg coordinate NL, reported LP, reported DP)
    "lambic2017_nonlineardyn": ("Lambić (2017), Nonlinear Dyn.", 106.75, None, 0.0391),
    "liu2018_applsci": ("Liu, Zhang, Wang (2018), Appl. Sci.", 104.50, 0.125, 0.0469),
    "javeed2020_mtap": ("Javeed et al. (2020), Multimed. Tools Appl.", 107.50, 0.148, 0.03625),
    "hua2021_nonlineardyn": ("Hua et al. (2021), Nonlinear Dyn.", 105.25, None, 0.0547),
    "jiang2021_symmetry": ("Jiang and Ding (2021), Symmetry", 106.75, 0.1328, None),
    "aslam2022_peerj": ("Aslam et al. (2022), PeerJ Comput. Sci.", 106.00, 0.1328, 0.0380),
    "zhou2023_nonlineardyn": ("Zhou et al. (2023), Nonlinear Dyn.", 105.25, 0.1328, 0.0390),
    "zhang2024_mathematics": ("Zhang et al. (2024), Mathematics", 106.50, 0.1320, None),
    "ozpolat2025_entropy": ("Özpolat et al. (2025), Entropy", 105.50, 0.1406, 0.0469),
    "liu2025_jips": ("Liu, Zhang, Zhang (2025), JIPS", 105.75, 0.1328, 0.0469),
    "akyol2025_biomimetics": ("Akyol (2025), Biomimetics", 109.75, 0.1328, 0.0391),
    "saleem2026_scirep": ("Saleem et al. (2026), Sci. Rep.", 111.75, 0.125, 0.0391),
    "alshammari2026_sensors": ("Alshammari et al. (2026), Sensors", None, None, 0.03125),
    "said2026_scirep_s1": ("Said et al. (2026), Sci. Rep., S-box 1", 112.75, 0.1420, 0.0832),
    "said2026_scirep_s2": ("Said et al. (2026), Sci. Rep., S-box 2", 112.75, 0.1290, 0.0293),
    # optimization-based baseline (pseudo-random seed, cost on the Walsh spectrum); the paper reports
    # vectorial NL 104 and DU 8 for its best 8x8 S-boxes, not the average coordinate NL
    "freyre2020_symmetry": ("Freyre-Echevarría et al. (2020), Symmetry", None, None, None),
}


def job(name):
    S = np.array(json.load(open(f"external/sboxes/{name}.json"))["sbox"])
    m, q = analyse(S), pqc_report(S)
    inv = q["T6"]["invariant_subspaces"]
    return name, {
        "bijective": m["bijective"], "nl_coordinates": m["nl_coordinates"], "nl_coord_min": m["nl_coord_min"],
        "nl_coord_avg": m["nl_coord_avg"], "nl_coord_max": m["nl_coord_max"], "nl_vectorial": m["nl_vectorial"],
        "lp": m["lp"], "du": m["du"], "dp": m["dp"], "bu": m["bu"], "sac_mean": m["sac_mean"],
        "bic_nl_avg": m["bic_nl_avg"], "bic_sac_mean": m["bic_sac_mean"], "degree": m["degree"],
        "transparency_order": m["transparency_order"], "fixed_points": m["fixed_points"],
        "component_ai_min": q["T3"]["component_ai_min"], "quadratic_equations": q["T3"]["quadratic_equations"],
        "univariate_terms": q["T3"]["univariate_terms"], "linear_structures": q["T5"]["linear_structures"],
        "absolute_indicator": q["T5"]["absolute_indicator"],
        "invariant_dim_ge2": sum(v["with_invariant_coset"] for d, v in inv.items() if int(d) >= 2),
    }


def main():
    with ProcessPoolExecutor(max_workers=len(PUBLISHED)) as ex:
        res = dict(ex.map(job, PUBLISHED))
    out = {}
    for name, (label, rep_avg, rep_lp, rep_dp) in PUBLISHED.items():
        r = res[name]
        r.update(label=label, reported_avg=rep_avg, reported_lp=rep_lp, reported_dp=rep_dp,
                 avg_matches_report=None if rep_avg is None else abs(r["nl_coord_avg"] - rep_avg) < 1e-9)
        out[name] = r
        print(f"{label:42s} avg {r['nl_coord_avg']:.2f} (reported {rep_avg}) match={r['avg_matches_report']} | "
              f"NLvec {r['nl_vectorial']} LP {r['lp']:.4f} (rep {rep_lp}) DU {r['du']} DP {r['dp']:.4f} (rep {rep_dp}) "
              f"BU {r['bu']} AI {r['component_ai_min']} quad {r['quadratic_equations']} LS {r['linear_structures']} "
              f"inv>=2 {r['invariant_dim_ge2']} FP {r['fixed_points']}")
    json.dump(out, open("results/published_recomputed.json", "w"), indent=1, default=int)


if __name__ == "__main__":
    main()
