"""Equivalent-key and related-key tests of Stages 1-2.

(a) 10^6 random 512-bit keys: no two may give the same ranking permutation P or the same lattice
    state after the 2500 generation steps.
(b) Related keys: for 64 keys and each of the 512 single-bit flips, compare P and the final state,
    and the distance between the two orbits over the generation steps (do they ever merge?).
"""
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from sbox12d import gen  # noqa: E402
from sbox12d.core import N_ITER, N_OUT, SELF_W, NEIGH_W  # noqa: E402

N_RANDOM = int(os.environ.get("N_RANDOM", 1_000_000))
CHUNK = 10_000


def random_chunk(c):
    rng = np.random.default_rng([77, c])
    hp, hx = [], []
    for _ in range(CHUNK):
        key = rng.bytes(64)
        s, x = gen.run_orbit(gen.key_to_state(key), N_ITER, N_OUT, SELF_W, NEIGH_W)
        P = gen.ranking(s).astype(np.uint8)
        hp.append(hashlib.blake2b(P.tobytes(), digest_size=12).digest())
        hx.append(hashlib.blake2b(x.tobytes(), digest_size=12).digest())
    return hp, hx


def flip(key, pos):
    return (int.from_bytes(key, "big") ^ (1 << (511 - pos))).to_bytes(64, "big")


def orbit_states(x0):
    x = x0.copy()
    xn = np.empty(12)
    F = np.empty(12)
    out = np.empty((N_ITER, 12))
    for t in range(N_ITER):
        gen.lattice_step(x, F, xn, SELF_W, NEIGH_W)
        x[:] = xn
        out[t] = x
    return out


def related(k):
    rng = np.random.default_rng([78, k])
    key = rng.bytes(64)
    s0, x0 = gen.run_orbit(gen.key_to_state(key), N_ITER, N_OUT, SELF_W, NEIGH_W)
    P0 = gen.ranking(s0)
    X0 = orbit_states(gen.key_to_state(key))
    same_P = same_x = 0
    agree = []
    min_dist = np.inf
    for pos in range(512):
        k2 = flip(key, pos)
        s1, x1 = gen.run_orbit(gen.key_to_state(k2), N_ITER, N_OUT, SELF_W, NEIGH_W)
        P1 = gen.ranking(s1)
        same_P += int(np.array_equal(P0, P1))
        same_x += int(np.array_equal(x0, x1))
        agree.append(int(np.sum(P0 == P1)))
        if pos % 8 == 0:                                # full orbit distance for 64 flips per key
            X1 = orbit_states(gen.key_to_state(k2))
            min_dist = min(min_dist, float(np.abs(X0 - X1).max(axis=1).min()))
    return same_P, same_x, agree, min_dist


def main():
    t0 = time.time()
    n_chunks = N_RANDOM // CHUNK
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        res = list(ex.map(random_chunk, range(n_chunks)))
        rel = list(ex.map(related, range(64)))
    hp = [h for r in res for h in r[0]]
    hx = [h for r in res for h in r[1]]
    agree = [a for r in rel for a in r[2]]
    out = {"n_random_keys": len(hp), "distinct_P": len(set(hp)), "distinct_final_state": len(set(hx)),
           "related": {"base_keys": 64, "flips_per_key": 512, "pairs": 64 * 512,
                       "same_P": sum(r[0] for r in rel), "same_final_state": sum(r[1] for r in rel),
                       "P_positions_equal_mean": float(np.mean(agree)), "P_positions_equal_max": int(max(agree)),
                       "expected_equal_for_random_permutations": 1.0,
                       "min_state_distance_over_orbit": float(min(r[3] for r in rel)),
                       "orbit_pairs_checked": 64 * 64},
           "seconds": round(time.time() - t0)}
    os.makedirs(os.path.join(ROOT, "results/v2"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "results/v2/equiv_keys.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
