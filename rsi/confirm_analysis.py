"""Analysis fixed in rsi/confirm_PREREG.md. Refuses to run on an incomplete data set.
  python rsi/confirm_analysis.py            # the 200 new keys -> rsi/confirm_results.json
  python rsi/confirm_analysis.py test       # same code on the 100 keys of the article (known values), writes nothing
"""
import json, os, sys
import numpy as np
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'experiments', 'v2')]
from paired_v2 import boot_ci, holm, wilcoxon_p      # noqa: E402
REF, LOGI = '12D heterogeneous (paper)', '1D logistic map'
CRIT = {'NLv final': (lambda r: r['nl_vectorial'], 1.0, 'primary'), 'avg coord NL': (lambda r: r['nl_coord_avg'], 0.25, 'primary'),
        'NLv Stage 3': (lambda r: r['stage3']['nl_vectorial'], 1.0, 'secondary'),
        'min coord NL': (lambda r: r['nl_coord_min'], 1.0, 'secondary'), 'BU': (lambda r: r['bu'], 1.0, 'secondary')}
H = np.array([[1 - 2 * (bin(a & b).count('1') & 1) for b in range(256)] for a in range(256)])


def recheck(r):                                      # nonlinearities and DU again from the S-box, by the definitions
    S = np.array(r['sbox']); nl = 128 - np.abs(H @ H[S]).max(0) // 2
    du = max(np.bincount(S ^ S[np.arange(256) ^ a], minlength=256).max() for a in range(1, 256))
    return (sorted(S) == list(range(256)) and nl[1:].min() == r['nl_vectorial'] and du == r['du']
            and abs(np.mean([nl[1 << j] for j in range(8)]) - r['nl_coord_avg']) < 1e-9)


def main(test):
    path = 'results/v2/ablation_sboxes.jsonl' if test else 'results/v2/confirm_sboxes.jsonl'
    R = {}
    for l in open(os.path.join(ROOT, path), encoding='utf8'):
        r = json.loads(l); R.setdefault(r['variant'], {})[r['key']] = r
    if test:
        K = sorted(R[REF])
    else:
        import confirm_run
        K = confirm_run.keys()
    if len(R) != 6 or any(set(R[v]) != set(K) for v in R):
        sys.exit('incomplete: ' + str({v: len(R[v]) for v in R}))
    other = [v for v in R if v != REF]; rng = np.random.default_rng(1)
    out = {'keys': len(K), 'sboxes': 6 * len(K), 'recheck_failures': sum(not recheck(R[v][k]) for v in R for k in K),
           'DU_counts': {v: {int(a): int(b) for a, b in zip(*np.unique([R[v][k]['du'] for k in K], return_counts=True))} for v in R}, 'tests': {}}
    for name, (g, mar, role) in CRIT.items():
        M = {v: np.array([g(R[v][k]) for k in K], float) for v in R}
        ps = [wilcoxon_p(M[REF] - M[v]) for v in other]; T = {}
        for v, p, h in zip(other, ps, holm(ps)):
            d = M[REF] - M[v]; lo, hi = boot_ci(d, rng)
            T[v] = {'mean_diff': round(float(d.mean()), 4), 'ci95': [round(lo, 4), round(hi, 4)], 'equivalent': bool(-mar < lo and hi < mar),
                    'wilcoxon_p': round(p, 4), 'holm_p': round(h, 4), 'sd': round(float(d.std(ddof=1)), 3)}
        out['tests'][name] = {'role': role, 'margin': mar, 'means': {v: round(float(M[v].mean()), 4) for v in R},
                              'friedman_p': round(float(stats.friedmanchisquare(*M.values()).pvalue), 4), 'reference_minus_other': T}
    out['H1_all_ten_intervals_inside'] = all(t['equivalent'] for c in ('NLv final', 'avg coord NL') for t in out['tests'][c]['reference_minus_other'].values())
    out['H2_DU_8_for_every_sbox'] = all(set(d) == {8} for d in out['DU_counts'].values())
    b = out['tests']['BU']['reference_minus_other'][LOGI]
    out['H3_BU_lattice_below_logistic'] = bool(b['wilcoxon_p'] < 0.05 and b['mean_diff'] < 0)
    print(json.dumps(out, indent=1))
    if not test:
        json.dump(out, open(os.path.join(ROOT, 'rsi/confirm_results.json'), 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1:] == ['test'])
