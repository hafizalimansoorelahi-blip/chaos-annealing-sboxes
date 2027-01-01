"""Construction phi with rejection sampling; shared by the RSI baseline scripts."""
import hashlib, json, sys, time, collections
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(R / 'rsi'))
H = np.array([[(-1) ** bin(a & x).count('1') for x in range(256)] for a in range(256)], dtype=np.float32)
X = np.arange(256); XA = X[None, :] ^ X[1:, None]; OFF = (np.arange(255) * 256)[:, None]
def nl(s): return (128 - np.abs(H[1:, s] @ H).max(axis=1) / 2).astype(int)
def ddt_max(s): return int(np.bincount((OFF + (s[None, :] ^ s[XA])).ravel(), minlength=255 * 256).max())
PAR = np.array([bin(i).count('1') & 1 for i in range(256)], np.uint8); WT = np.array([bin(i).count('1') for i in range(256)])
def min_degree(s):
    f = PAR[(np.arange(1, 256)[:, None] & s[None, :])].copy()
    for i in range(8):
        hi = (X >> i) & 1 == 1; f[:, hi] ^= f[:, X[hi] ^ (1 << i)]
    return int((f * WT).max(axis=1).min())
def quad(s):
    s = [int(v) for v in s]; v = [x | (s[x] << 8) for x in range(256)]
    b = [sum(((v[x] >> i) & 1) << x for x in range(256)) for i in range(16)]
    piv = {}; n = 0
    for c in [(1 << 256) - 1] + b + [b[i] & b[j] for i in range(16) for j in range(i)]:
        while c and c.bit_length() in piv: c ^= piv[c.bit_length()]
        if c: piv[c.bit_length()] = c
        else: n += 1
    return n
def mul(a, b, p=0x13):
    r = 0
    while b:
        if b & 1: r ^= a
        a <<= 1; b >>= 1
        if a & 16: a ^= p
    return r
INV = [0] + [next(y for y in range(1, 16) if mul(x, y) == 1) for x in range(1, 16)]
BASE = np.zeros(256, int)
for l in range(1, 16):
    for r in range(1, 16):
        l1 = INV[mul(l, r)]; BASE[l << 4 | r] = l1 << 4 | mul(l1, INV[r])
def phi(h1, h2):
    s = BASE.copy()
    for l in range(16): s[l << 4] = (h1[l] << 4) if h1[l] else h2[0]
    for r in range(1, 16): s[r] = h2[r]
    return s
assert mul(INV[7], 7) == 1
def passes(s, target):
    n = nl(s)
    if n.min() < target or ddt_max(s) > 8 or min_degree(s) < 7: return None
    return n if quad(s) == 0 else None

class Stream:
    def __init__(s, key): s.b = hashlib.shake_256(b'phi-baseline' + key).digest(1 << 17); s.i = 0
    def below(s, n):
        while True:
            v = int.from_bytes(s.b[s.i:s.i + 2], 'little'); s.i += 2
            if v < 65536 // n * n: return v % n
    def perm(s, n):
        p = list(range(n))
        for i in range(n - 1, 0, -1): j = s.below(i + 1); p[i], p[j] = p[j], p[i]
        return p
    def gl8(s):
        while True:
            m = [s.below(256) for _ in range(8)]; red = {}
            for v in m:
                while v and v.bit_length() in red: v ^= red[v.bit_length()]
                if v: red[v.bit_length()] = v
            if len(red) == 8: return np.array([sum((PAR[m[i] & x]) << i for i in range(8)) for x in range(256)])
def generate(st, target):
    tries = 0
    while True:
        tries += 1; s = phi(st.perm(16), st.perm(16))
        if passes(s, target) is not None: break
    A, B = st.gl8(), st.gl8(); a, b = st.below(256), st.below(256)
    return A[s[B[X] ^ a]] ^ b, tries
