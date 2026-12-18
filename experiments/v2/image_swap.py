"""Image-cipher demonstration with the revised keystream, and an S-box swap.

The cipher is the one of experiments/image_app.py (two chained substitution passes); only the
keystream now comes from the portable lattice (sbox12d.gen). The same cipher, key and images are
run with many S-boxes: S-boxes I and II (revised), AES, the power map x^7, the identity, a linear
S-box (rotation by one bit), the published S-boxes of the comparison table and 20 random
permutations. A metric that is the same for the identity S-box and for S-box I measures the
keystream and the chaining, not the S-box.

Threat model of the demonstration: ciphertext-only and chosen-plaintext differential observation
(NPCR/UACI) under a fixed key, and key sensitivity; no nonce, so the same key and image give the
same ciphertext. It is not a proposal of an image cipher.
"""
import glob
import json
import os
import sys
import time

import numpy as np
from numba import njit
from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from experiments.image_app import _decrypt, _encrypt, chi2, correlations, entropy, images, npcr_uaci  # noqa: E402
from experiments.image_app import npcr_uaci_critical  # noqa: E402
from experiments.util import flip_bit  # noqa: E402
from sbox12d import gen  # noqa: E402
from sbox12d.core import N_DIM, NEIGH_W, POW7, SELF_W, aes_sbox  # noqa: E402

TRIALS = int(os.environ.get("TRIALS", 100))
N_RANDOM = 20


@njit(cache=True)
def keystream(x0, n_bytes):
    x = x0.copy()
    xn = np.empty(N_DIM)
    F = np.empty(N_DIM)
    out = np.empty(n_bytes + 3, dtype=np.int64)
    k = 0
    while k < n_bytes:
        gen.lattice_step(x, F, xn, SELF_W, NEIGH_W)
        x[:] = xn
        u = np.int64(gen.scalar_output(x) * 4294967296.0)
        for j in range(4):
            out[k] = (u >> (8 * j)) & 255
            k += 1
    return out[:n_bytes]


def ks_for(key, n_pixels):
    _, x = gen.run_orbit(gen.key_to_state(key), 2500, 1, SELF_W, NEIGH_W)
    return keystream(x, 2 * n_pixels + 16)


def sbox_set():
    sel = json.load(open(os.path.join(ROOT, "results/v2/selected.json")))
    boxes = [("S-box I", sel["S-box I"]["sbox"]), ("S-box II", sel["S-box II"]["sbox"]),
             ("AES", aes_sbox().tolist()), ("x^7", POW7.tolist()), ("identity", list(range(256))),
             ("rotl1 (linear)", [((v << 1) | (v >> 7)) & 255 for v in range(256)])]
    for p in sorted(glob.glob(os.path.join(ROOT, "external/sboxes/*.json"))):
        name = os.path.splitext(os.path.basename(p))[0]
        boxes.append((name, json.load(open(p))["sbox"]))
    rng = np.random.default_rng(4242)
    boxes += [(f"random_{i}", rng.permutation(256).tolist()) for i in range(N_RANDOM)]
    return boxes


def main():
    key = np.random.default_rng(777).bytes(64)
    imgs = images()
    flat = {k: v.astype(np.int64).ravel() for k, v in imgs.items()}
    t = time.time()
    KS = {k: ks_for(key, v.size) for k, v in flat.items()}
    t_ks = time.time() - t
    flips = np.linspace(0, 511, 16).astype(int)
    KS_flip = {k: [ks_for(flip_bit(key, int(p)), v.size) for p in flips] for k, v in flat.items()}
    # the same plaintext changes for every S-box (paired design)
    rng = np.random.default_rng(2026)
    changes = {k: [(int(rng.integers(0, v.size)), int(rng.integers(1, 256))) for _ in range(TRIALS)]
               for k, v in flat.items()}
    out = {"key": key.hex(), "trials": TRIALS, "keystream_seconds_all_images": t_ks, "sboxes": {}}
    for name, S in sbox_set():
        S = np.asarray(S, np.int64)
        assert sorted(S.tolist()) == list(range(256)), name
        Sinv = np.empty(256, np.int64)
        Sinv[S] = np.arange(256)
        res = {}
        for iname, p in flat.items():
            ks = KS[iname]
            c = _encrypt(p, S, ks)
            t0 = time.perf_counter()
            for _ in range(5):
                _encrypt(p, S, ks)
            t_enc = (time.perf_counter() - t0) / 5
            ok = bool(np.array_equal(_decrypt(c, Sinv, ks), p))
            n_crit, u_lo, u_hi = npcr_uaci_critical(p.size, 0.05)
            nu = []
            for pos, d in changes[iname]:
                p2 = p.copy()
                p2[pos] = (p2[pos] + d) % 256
                nu.append(npcr_uaci(c, _encrypt(p2, S, ks)))
            nu = np.array(nu)
            ks_enc = [float(np.mean(_encrypt(p, S, k2) != c) * 100) for k2 in KS_flip[iname]]
            ks_dec = [float(np.mean(_decrypt(c, Sinv, k2) != p) * 100) for k2 in KS_flip[iname]]
            shape = imgs[iname].shape
            C = c.reshape(shape).astype(np.uint8)
            res[iname] = {"decrypt_ok": ok, "entropy": entropy(C), "chi2": chi2(C),
                          "corr": correlations(C), "npcr_mean": float(nu[:, 0].mean()),
                          "uaci_mean": float(nu[:, 1].mean()),
                          "npcr_pass": int(np.sum(nu[:, 0] >= n_crit)),
                          "uaci_pass": int(np.sum((nu[:, 1] >= u_lo) & (nu[:, 1] <= u_hi))),
                          "keysens_pct_mean": float(np.mean(ks_enc)),
                          "wrongkey_pct_mean": float(np.mean(ks_dec)),
                          "encrypt_MBps": p.size / t_enc / 1e6}
        tot = len(flat) * TRIALS
        pn = sum(r["npcr_pass"] for r in res.values())
        pu = sum(r["uaci_pass"] for r in res.values())
        res["_total"] = {"npcr_pass": pn, "uaci_pass": pu, "trials": tot,
                         "npcr_binom_p_vs_95": binomtest(pn, tot, 0.95).pvalue,
                         "uaci_binom_p_vs_95": binomtest(pu, tot, 0.95).pvalue}
        out["sboxes"][name] = res
        r = res["Cameraman"]
        print(f"{name:26s} H={r['entropy']:.4f} chi2={r['chi2']:7.1f} |corr|max="
              f"{max(abs(v) for v in r['corr'].values()):.4f} NPCR={r['npcr_mean']:.4f} UACI={r['uaci_mean']:.4f} "
              f"pass N {pn}/{tot} U {pu}/{tot} keysens={r['keysens_pct_mean']:.3f} "
              f"{r['encrypt_MBps']:.1f} MB/s", flush=True)
    json.dump(out, open(os.path.join(ROOT, "results/v2/image_swap.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
