"""Count, per operating point, the batch S-boxes that have a component of algebraic immunity 3, and how many
such components each has. Writes results/v2/ai_count.json."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from sbox12d.pqc import algebraic_immunity  # noqa: E402


def low_ai(S):
    S = np.array(S)
    n = 0
    for b in range(1, 256):
        f = np.array([bin(b & int(s)).count("1") & 1 for s in S], np.uint8)
        if algebraic_immunity(f) < 4:
            n += 1
    return n


def main():
    R = sorted((json.loads(line) for line in open(os.path.join(ROOT, "results/v2/batch.jsonl"))),
               key=lambda r: r["idx"])
    out = {}
    with ProcessPoolExecutor(int(os.environ.get("NPROC", 4))) as ex:
        for op in ("constrained", "unconstrained"):
            n = list(ex.map(low_ai, [r[op]["final"] for r in R], chunksize=4))
            out[op] = {"sboxes_with_ai3_component": sum(1 for v in n if v), "ai3_components_max": max(n),
                       "ai3_components_total": sum(n), "per_key": n}
            print(op, {k: v for k, v in out[op].items() if k != "per_key"}, flush=True)
    json.dump(out, open(os.path.join(ROOT, "results/v2/ai_count.json"), "w"))


if __name__ == "__main__":
    main()
