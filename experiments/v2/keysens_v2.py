"""Key sensitivity of the complete revised pipeline: flip 64 key bits spread over the key of
S-box I (and of S-box II), rerun the whole pipeline, count changed S-box entries."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from experiments.util import flip_bit  # noqa: E402
from sbox12d import gen  # noqa: E402

POSITIONS = [round(p * 511 / 63) for p in range(64)]


def flipped(args):
    key_hex, pos, constrained = args
    return pos, gen.pipeline(flip_bit(bytes.fromhex(key_hex), pos), constrained=constrained).tolist()


def main():
    sel = json.load(open(os.path.join(ROOT, "results/v2/selected.json")))
    out = {}
    with ProcessPoolExecutor(int(os.environ.get("NPROC", os.cpu_count()))) as ex:
        for tag in ("S-box I", "S-box II"):
            s = sel[tag]
            res = list(ex.map(flipped, [(s["key"], p, s["operating_point"] == "constrained") for p in POSITIONS]))
            base = np.array(s["sbox"])
            dd = np.array([np.mean(np.array(S1) != base) for _, S1 in res])
            out[tag] = {"n_bits": len(dd), "mean": float(dd.mean()), "min": float(dd.min()), "max": float(dd.max()),
                        "unchanged": int(np.sum(dd == 0)), "ideal": 255 / 256,
                        "per_bit": {str(p): float(v) for (p, _), v in zip(res, dd)}}
            print(tag, {k: v for k, v in out[tag].items() if k != "per_bit"}, flush=True)
    json.dump(out, open(os.path.join(ROOT, "results/v2/keysens_v2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
