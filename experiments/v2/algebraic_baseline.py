"""Algebraic key-dependent baseline: S_K(x) = A inv(B x + b) + a over GF(2)^8, where
inv is the multiplicative inverse in GF(2^8) (0 -> 0) and the invertible matrices A, B and the
constants a, b come from SHAKE-256(K). Affine equivalence keeps NL, DU, BU and the number of
quadratic equations of the inverse map, so every key gives NL 112 and DU 4, but also the
bilinear relations that algebraic attacks use. Same 300 keys as the batch."""
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from sbox12d.metrics import analyse  # noqa: E402
from sbox12d.pqc import component_ai, quadratic_equations  # noqa: E402

KEYS = json.load(open(os.path.join(ROOT, "experiments/portability/keys300.json")))


def gmul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a = ((a << 1) ^ 0x11B) & 0xFF if a & 0x80 else a << 1
        b >>= 1
    return r


INV = [0] * 256
for _x in range(1, 256):
    INV[_x] = next(y for y in range(1, 256) if gmul(_x, y) == 1)


def rank8(rows):
    rows, r = list(rows), 0
    for bit in range(8):
        piv = next((i for i in range(r, 8) if rows[i] >> bit & 1), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(8):
            if i != r and rows[i] >> bit & 1:
                rows[i] ^= rows[r]
        r += 1
    return r


def matrices(key):
    stream = hashlib.shake_256(b"affine-baseline" + key).digest(4096)
    pos, out = 0, []
    while len(out) < 2:
        rows = list(stream[pos:pos + 8])
        pos += 8
        if rank8(rows) == 8:
            out.append(rows)
    return out[0], out[1], stream[pos], stream[pos + 1]


def apply(rows, x):
    """y_i = parity(rows[i] & x)."""
    return sum((bin(rows[i] & x).count("1") & 1) << i for i in range(8))


def sbox(key):
    A, B, a, b = matrices(key)
    return np.array([apply(A, INV[apply(B, x) ^ b]) ^ a for x in range(256)], np.int64)


def one(idx):
    S = sbox(bytes.fromhex(KEYS[idx]))
    m = analyse(S)
    ai_min, _ = component_ai(S)
    return {"idx": idx, "nl_vectorial": m["nl_vectorial"], "nl_coord_avg": m["nl_coord_avg"], "du": m["du"],
            "bu": m["bu"], "fixed_points": m["fixed_points"], "quadratic_equations": quadratic_equations(S),
            "component_ai_min": ai_min, "degree": m["degree"]}


def main():
    with ProcessPoolExecutor(int(os.environ.get("NPROC", 4))) as ex:
        R = list(ex.map(one, range(int(sys.argv[1]) if len(sys.argv) > 1 else len(KEYS))))
    out = {"n": len(R)}
    for f in ("nl_vectorial", "nl_coord_avg", "du", "bu", "quadratic_equations", "component_ai_min", "degree",
              "fixed_points"):
        v = [r[f] for r in R]
        out[f] = {"min": min(v), "max": max(v), "mean": float(np.mean(v))}
    out["distinct"] = len({tuple(sbox(bytes.fromhex(KEYS[r["idx"]])).tolist()) for r in R})
    json.dump(out, open(os.path.join(ROOT, "results/v2/algebraic_baseline.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
