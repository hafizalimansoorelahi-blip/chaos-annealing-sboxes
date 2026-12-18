"""Application: image encryption with S-box I and a keystream from the 12D lattice.

Two chained substitution passes (forward, then backward over the pixel sequence):
    c_i = S[p_i xor k_i xor (h >> 24)],   h <- ((h xor c_i) * 0x9E3779B1 + K) mod 2^32
with a 32-bit chaining state h (initial value and K from the keystream). The update is injective
in h, so two states that differ once differ for the rest of the pass and a single-pixel change
reaches every cipher pixel. Keystream bytes are the four bytes of floor(2^32 s_t) of the lattice
orbit after the 2500-step transient, seeded by SHAKE-256(key).
"""
import json
import os
import sys
import time

import numpy as np
from numba import njit
from skimage import data
from skimage.color import rgb2gray

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sbox12d.core import N_DIM, SELF_W, NEIGH_W, key_to_state, lattice_step, run_orbit, scalar_output  # noqa: E402
from experiments.util import flip_bit  # noqa: E402


@njit(cache=True)
def keystream(x0, n_bytes):
    x = x0.copy()
    xn = np.empty(N_DIM)
    F = np.empty(N_DIM)
    out = np.empty(n_bytes + 3, dtype=np.int64)
    k = 0
    while k < n_bytes:
        lattice_step(x, F, xn, SELF_W, NEIGH_W)
        x[:] = xn
        u = np.int64(scalar_output(x) * 4294967296.0)
        for j in range(4):
            out[k] = (u >> (8 * j)) & 255
            k += 1
    return out[:n_bytes]


MASK32 = 0xFFFFFFFF
MULT = 0x9E3779B1


@njit(cache=True)
def _word(ks, j):
    return (ks[j] | (ks[j + 1] << 8) | (ks[j + 2] << 16) | (ks[j + 3] << 24)) & MASK32


@njit(cache=True)
def _encrypt(p, S, ks):
    n = p.size
    c = p.copy()
    h, K = _word(ks, 2 * n), _word(ks, 2 * n + 4)
    for i in range(n):                       # pass 1, forward
        c[i] = S[c[i] ^ ks[i] ^ (h >> 24)]
        h = (((h ^ c[i]) * MULT) + K) & MASK32
    h, K = _word(ks, 2 * n + 8), _word(ks, 2 * n + 12)
    for i in range(n - 1, -1, -1):           # pass 2, backward
        c[i] = S[c[i] ^ ks[n + i] ^ (h >> 24)]
        h = (((h ^ c[i]) * MULT) + K) & MASK32
    return c


@njit(cache=True)
def _decrypt(c, Sinv, ks):
    n = c.size
    mid = c.copy()
    h, K = _word(ks, 2 * n + 8), _word(ks, 2 * n + 12)
    for i in range(n - 1, -1, -1):           # undo pass 2
        mid[i] = Sinv[c[i]] ^ ks[n + i] ^ (h >> 24)
        h = (((h ^ c[i]) * MULT) + K) & MASK32
    p = mid.copy()
    h, K = _word(ks, 2 * n), _word(ks, 2 * n + 4)
    for i in range(n):                       # undo pass 1
        p[i] = Sinv[mid[i]] ^ ks[i] ^ (h >> 24)
        h = (((h ^ mid[i]) * MULT) + K) & MASK32
    return p


def lattice_state(key):
    _, x = run_orbit(key_to_state(key, "shake"), 2500, 1, SELF_W, NEIGH_W)
    return x


def encrypt(img, S, key):
    flat = img.astype(np.int64).ravel()
    ks = keystream(lattice_state(key), 2 * flat.size + 16)
    return _encrypt(flat, np.asarray(S, np.int64), ks).reshape(img.shape)


def decrypt(cimg, S, key):
    S = np.asarray(S, np.int64)
    Sinv = np.empty(256, np.int64)
    Sinv[S] = np.arange(256)
    flat = cimg.astype(np.int64).ravel()
    ks = keystream(lattice_state(key), 2 * flat.size + 16)
    return _decrypt(flat, Sinv, ks).reshape(cimg.shape)


def entropy(img):
    h = np.bincount(img.ravel(), minlength=256) / img.size
    h = h[h > 0]
    return float(-(h * np.log2(h)).sum())


def chi2(img):
    h = np.bincount(img.ravel(), minlength=256)
    e = img.size / 256
    return float(((h - e) ** 2 / e).sum())


def correlations(img):
    a = img.astype(float)
    pairs = {"H": (a[:, :-1], a[:, 1:]), "V": (a[:-1, :], a[1:, :]), "D": (a[:-1, :-1], a[1:, 1:])}
    return {k: float(np.corrcoef(u.ravel(), v.ravel())[0, 1]) for k, (u, v) in pairs.items()}


def npcr_uaci(c1, c2):
    d = c1.astype(int) - c2.astype(int)
    return float(np.mean(d != 0) * 100), float(np.mean(np.abs(d)) / 255 * 100)


def npcr_uaci_critical(T, alpha=0.05, F=255):
    """Critical values of the NPCR and UACI randomness tests (Wu, Noonan and Agaian, 2011), in %."""
    from scipy.stats import norm
    n_star = (F - norm.ppf(1 - alpha) * np.sqrt(F / T)) / (F + 1)
    mu_u = (F + 2) / (3 * F + 3)
    sd_u = np.sqrt((F + 2) * (F ** 2 + 2 * F + 3) / (18 * (F + 1) ** 2 * F * T))
    z = norm.ppf(1 - alpha / 2)
    return 100 * n_star, 100 * (mu_u - z * sd_u), 100 * (mu_u + z * sd_u)


def images():
    return {"Cameraman": data.camera(), "Moon": data.moon(),
            "Astronaut": (rgb2gray(data.astronaut()) * 255).round().astype(np.uint8),
            "Black": np.zeros((256, 256), np.uint8)}


def main():
    S = json.load(open("results/high_avg_nl_sboxes.json"))["S_H1"]["sbox"]
    key = np.random.default_rng(777).bytes(64)
    rng = np.random.default_rng(778)
    out = {"key": key.hex()}
    encrypt(np.zeros((8, 8), np.uint8), S, key)          # compile
    for name, img in images().items():
        t = time.time()
        c = encrypt(img, S, key)
        enc_t = time.time() - t
        ok = bool(np.array_equal(decrypt(c, S, key), img.astype(np.int64)))
        # NPCR/UACI: 50 random single-pixel changes
        nu = []
        for _ in range(50):
            p2 = img.astype(np.int64).copy()
            i, j = rng.integers(0, img.shape[0]), rng.integers(0, img.shape[1])
            p2[i, j] = (p2[i, j] + 1) % 256
            nu.append(npcr_uaci(c, encrypt(p2, S, key)))
        nu = np.array(nu)
        n_crit, u_lo, u_hi = npcr_uaci_critical(img.size, 0.05)
        npcr_pass = int(np.sum(nu[:, 0] >= n_crit))
        uaci_pass = int(np.sum((nu[:, 1] >= u_lo) & (nu[:, 1] <= u_hi)))
        # key sensitivity: flip one key bit (16 positions spread over the key)
        ks_enc, ks_dec = [], []
        for pos in np.linspace(0, 511, 16).astype(int):
            k2 = flip_bit(key, int(pos))
            ks_enc.append(np.mean(encrypt(img, S, k2) != c) * 100)
            ks_dec.append(np.mean(decrypt(c, S, k2) != img) * 100)
        out[name] = {"shape": list(img.shape), "decrypt_ok": ok, "encrypt_seconds": round(enc_t, 4),
                     "throughput_MBps": round(img.size / enc_t / 1e6, 2),
                     "entropy_plain": entropy(img), "entropy_cipher": entropy(c),
                     "chi2_plain": chi2(img), "chi2_cipher": chi2(c),
                     "corr_plain": correlations(img), "corr_cipher": correlations(c),
                     "npcr_mean": float(nu[:, 0].mean()), "npcr_min": float(nu[:, 0].min()),
                     "uaci_mean": float(nu[:, 1].mean()), "uaci_min": float(nu[:, 1].min()),
                     "uaci_max": float(nu[:, 1].max()),
                     "npcr_critical_005": n_crit, "uaci_interval_005": [u_lo, u_hi],
                     "npcr_pass_of_50": npcr_pass, "uaci_pass_of_50": uaci_pass,
                     "keysens_encrypt_pct_mean": float(np.mean(ks_enc)),
                     "keysens_wrong_key_decrypt_pct_mean": float(np.mean(ks_dec))}
        np.save(f"results/cipher_{name}.npy", c)
        r = out[name]
        print(f"{name:10s} ok={ok} H={r['entropy_cipher']:.4f} chi2={r['chi2_cipher']:.1f} "
              f"corr={ {k: round(v, 4) for k, v in r['corr_cipher'].items()} } NPCR={r['npcr_mean']:.4f} "
              f"(min {r['npcr_min']:.4f}) UACI={r['uaci_mean']:.4f} [{r['uaci_min']:.3f},{r['uaci_max']:.3f}] "
              f"keysens={r['keysens_encrypt_pct_mean']:.3f}% wrongkey={r['keysens_wrong_key_decrypt_pct_mean']:.3f}% "
              f"{r['throughput_MBps']} MB/s")
    json.dump(out, open("results/image_app.json", "w"), indent=1)


if __name__ == "__main__":
    main()
