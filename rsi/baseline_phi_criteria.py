"""BU, LP, BIC-NL and fixed points of the 300 baseline S-boxes of rsi/baseline_phi.json (exact, 6 processes)."""
import json, numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
R = Path(__file__).resolve().parent.parent; X = np.arange(256); XA = X[None, :] ^ X[1:, None]
H = np.array([[(-1) ** bin(a & x).count('1') for x in range(256)] for a in range(256)], dtype=np.float32)
def one(s):
    s = np.array(s); inv = np.argsort(s); m = 0
    for b in range(1, 256):
        g = inv[s ^ b]; m = max(m, int(((g[None, :] ^ g[XA]) == X[1:, None]).sum(axis=1).max()))
    n = 128 - np.abs(H[:, s] @ H).max(axis=1) / 2
    return m, float(np.mean([n[(1 << i) | (1 << j)] for i in range(8) for j in range(i)])), int((s == X).sum()), int((s == X ^ 255).sum()), float(min(n[1 << j] for j in range(8)))
if __name__ == '__main__':
    d = json.load(open(R / 'rsi/baseline_phi.json'))
    with ProcessPoolExecutor(6) as ex: o = np.array(list(ex.map(one, [r['s'] for r in d], chunksize=10)))
    for i, k in enumerate(('BU', 'BIC-NL avg', 'fixed', 'opposite fixed', 'min coordinate NL')): print(k, round(o[:, i].mean(), 3), o[:, i].min(), o[:, i].max())
    nlv = np.array([r['nlv'] for r in d]); print('LP mean', ((128 - nlv) / 256).mean(), 'DU counts', dict(zip(*np.unique([r['du'] for r in d], return_counts=True))))
