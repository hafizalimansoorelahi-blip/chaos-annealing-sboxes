"""Power-map ablation on the final pipeline: keys 0..99 of the batch, S0 = x^7 o P
instead of S0 = P, then the same Stage 3 and constrained Stage 4. The runs without x^7 are the
batch itself (results/v2/batch.jsonl, constrained operating point)."""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from sbox12d import gen  # noqa: E402
from sbox12d.core import ALL_COMPONENTS, N_ITER, N_OUT, POW7, SELF_W, NEIGH_W  # noqa: E402
from sbox12d.metrics import analyse  # noqa: E402

OUT = os.path.join(ROOT, "results/v2/x7_ablation.jsonl")
KEYS = json.load(open(os.path.join(ROOT, "experiments/portability/keys300.json")))
KEEP = ("nl_vectorial", "nl_coord_avg", "nl_coord_min", "nl_coordinates", "du", "lp", "bu", "sac_mean",
        "bic_nl_min", "transparency_order", "degree")


def run_key(idx):
    key = bytes.fromhex(KEYS[idx])
    s, x = gen.run_orbit(gen.key_to_state(key), N_ITER, N_OUT, SELF_W, NEIGH_W)
    S0 = POW7[gen.ranking(s)]
    S3, _, _, _, _ = gen.anneal(S0, x, gen.STAGE3, ALL_COMPONENTS)
    S4, _, _, _, _ = gen.anneal(S3, x, gen.STAGE4, gen.STAGE4_WEIGHTS, gen.walsh_max(S3),
                                gen.differential_uniformity(S3))
    T = gen.apply_output_rows(S4, gen.best_output_basis(S4))
    c, _, _ = gen.output_constant(T)
    a0 = analyse(S0)
    a3 = analyse(S3, full=False)
    a = analyse(T ^ c)
    return {"idx": idx, "key": KEYS[idx], "with_x7": True, "final": (T ^ c).tolist(),
            "S0_metrics": {k: a0[k] for k in ("nl_vectorial", "nl_coord_avg", "du", "degree")},
            "S3_metrics": {k: a3[k] for k in ("nl_vectorial", "nl_coord_avg", "du")},
            "metrics": {k: a[k] for k in KEEP}}


def main(n=100):
    done = set()
    if os.path.exists(OUT):
        done = {json.loads(line)["idx"] for line in open(OUT)}
    todo = [i for i in range(n) if i not in done]
    t0 = time.time()
    with ProcessPoolExecutor(os.cpu_count()) as ex, open(OUT, "a") as f:
        futs = [ex.submit(run_key, i) for i in todo]
        for k, fu in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fu.result()) + "\n")
            f.flush()
            if k % 16 == 0 or k == len(todo):
                print(f"x7 {k}/{len(todo)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
