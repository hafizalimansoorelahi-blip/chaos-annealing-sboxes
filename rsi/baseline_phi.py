"""Check of the closest non-chaotic prior work: the 4-bit construction phi used by Freyre et al.,
Rev. Investig. Oper. 44(2), 231-248 (2023), with the code of rsi/ (written from the definitions).
(1) Table 3 of that paper: share of random (h1, h2) that pass NL>=100, DU<=8, degree 7, graph AI 3.
(2) A key-dependent baseline with the 300 batch keys: SHAKE-256(key) supplies h1, h2, the affine layers A, B and
    constants; pairs (h1, h2) are drawn until NL >= 104, DU <= 8, minimum degree 7 and no quadratic equation.
    This is plain rejection sampling, simpler than their K-DOA local search. Integer arithmetic only decides
    the output (the float32 matrix product is exact: all values are integers below 2^24)."""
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

rng = np.random.default_rng(2026); N = 20000; h = collections.Counter(); t = time.time()
for _ in range(N):
    s = phi(rng.permutation(16), rng.permutation(16)); n = passes(s, 100)
    if n is not None: h[int(n.min())] += 1
assert sorted(s) == list(range(256))
print(f'(1) {N} random pairs: pass {100 * sum(h.values()) / N:.2f}% (paper 7.72%)', dict(sorted(h.items())), f'{time.time() - t:.0f} s')
print('    paper shares per 100: NL100 0.10, NL102 2.53, NL104 5.03, NL106 0.056')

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
def generate(key, target):
    st = Stream(key); tries = 0
    while True:
        tries += 1; s = phi(st.perm(16), st.perm(16))
        if passes(s, target) is not None: break
    A, B = st.gl8(), st.gl8(); a, b = st.below(256), st.below(256)
    return A[s[B[X] ^ a]] ^ b, tries
def bu(s):
    inv = np.argsort(s); m = 0
    for b in range(1, 256):
        g = inv[s ^ b]                              # g(x) = S^-1(S(x)^b); count g(x)^g(x^a) = a
        m = max(m, int(((g[None, :] ^ g[XA]) == X[1:, None]).sum(axis=1).max()))
    return m
keys = [bytes.fromhex(json.loads(l)['key']) for l in open(R / 'results/v2/batch.jsonl', encoding='utf-8')]
res = []; t = time.time()
for k in keys:
    t0 = time.perf_counter(); s, tr = generate(k, 104); dt = time.perf_counter() - t0
    n = nl(s); res.append(dict(nlv=int(n.min()), avg=float(np.mean([n[(1 << j) - 1] for j in range(8)])), du=ddt_max(s), deg=min_degree(s), quad=quad(s), tries=tr, t=dt, s=[int(v) for v in s]))
for r in res[:40]: r['bu'] = bu(np.array(r['s']))
f = lambda m: (round(float(np.mean([r[m] for r in res])), 3), min(r[m] for r in res), max(r[m] for r in res))
print(f'(2) {len(res)} batch keys, target NL 104 ({time.time() - t:.0f} s):', {m: f(m) for m in ('nlv', 'avg', 'du', 'deg', 'quad', 'tries')}, 'NLv counts', dict(collections.Counter(r['nlv'] for r in res)),
      'median ms per key', round(1000 * float(np.median([r['t'] for r in res])), 1), 'distinct', len({tuple(r['s']) for r in res}), 'BU (40 keys)', (np.mean([r['bu'] for r in res[:40]]), min(r['bu'] for r in res[:40]), max(r['bu'] for r in res[:40])))
json.dump(res, open(R / 'rsi/baseline_phi.json', 'w'))
