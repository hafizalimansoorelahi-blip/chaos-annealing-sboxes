"""Hash of the Metropolis acceptance probabilities exp(-d/T) that the annealing can use.

Every temperature of the schedule (T0 = 100, T <- max(0.3, 0.97 T) per epoch, 200 epochs) and every
integer cost increase d with d/T <= 746 (larger d give 0). The annealing is otherwise integer
arithmetic, so equal hashes on two platforms, together with equal orbit streams, make the
pipeline output equal.
Usage: python expcheck.py [portable|numba]
"""
import hashlib
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def temperatures():
    T, out = 100.0, [100.0]
    for _ in range(199):
        T = max(0.3, 0.97 * T)
        out.append(T)
    return sorted(set(out))


def main(kind):
    if kind == "numba":
        from sbox12d.gen import exp_neg
    else:
        try:
            from sbox12d.pmath import exp_neg
        except ImportError:
            from pmath import exp_neg
    h = hashlib.sha256()
    n = 0
    Ts = temperatures()
    for T in Ts:
        h.update(struct.pack("<d", T))
        for d in range(1, int(746 * T) + 2):
            h.update(struct.pack("<d", exp_neg(-d / T)))
            n += 1
    import platform
    print(platform.platform(), kind, "temperatures", len(Ts), "values", n, "sha256", h.hexdigest())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "portable")
