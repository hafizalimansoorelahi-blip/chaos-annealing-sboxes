"""Basis nonlinearity NL_B (Theorem 3), its invariance, and the constants of Theorems 1 and 2. Deterministic."""
import sys,os,json,glob,numpy as np
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0,ROOT); sys.path.insert(0,ROOT+'/rsi/novelty_2027')
X=np.arange(256); PAR=np.array([bin(i).count('1')&1 for i in range(256)]); H=1-2*PAR[np.bitwise_and.outer(X,X)]
def comp(s): return 128-np.abs((1-2*PAR[np.bitwise_and.outer(X,np.asarray(s))])@H).max(1)//2
def greedy(nl):
    piv={}; got=[]
    for b in sorted(range(1,256),key=lambda b:(-nl[b],b)):
        r=b
        while r:
            p=r.bit_length()-1
            if p in piv: r^=piv[p]
            else: piv[p]=r; got.append(int(nl[b])); break
        if len(got)==8: break
    return got
def rank_formula(nl):
    out=[]; vals=sorted(set(nl[1:].tolist()),reverse=True)
    def rk(h):
        piv={}
        for b in range(1,256):
            if nl[b]>=h:
                r=b
                while r:
                    p=r.bit_length()-1
                    if p in piv: r^=piv[p]
                    else: piv[p]=r; break
        return len(piv)
    R=[(h,rk(h)) for h in vals]
    return [next(h for h,k in R if k>=i) for i in range(1,9)]
def NB(s): nl=comp(s); g=greedy(nl); assert sorted(g)==sorted(rank_formula(nl)); return np.mean(g)
def line(n,s): nl=comp(s); print(f'{n:34s} NLv {nl[1:].min():4d}  avg coord {np.mean([nl[1<<j] for j in range(8)]):7.2f}  NL_B {NB(s):7.2f}')
for p in sorted(glob.glob(ROOT+'/external/sboxes/*.json')): line(os.path.basename(p)[:-5],json.load(open(p,encoding='utf-8'))['sbox'])
def batch(n,L):
    b=[NB(s) for s in L]; print(f'{n:34s} n={len(L)} NL_B mean {np.mean(b):.2f} range {min(b):.2f}-{max(b):.2f}')
batch('4-bit construction',[r['s'] for r in json.load(open(ROOT+'/rsi/baseline_phi.json'))])
rng=np.random.default_rng(20270102); rnd=[rng.permutation(256) for _ in range(300)]; batch('random permutations',rnd)
def gl():
    while True:
        r=[int(v) for v in rng.integers(1,256,8)]; piv={}
        for b in r:
            while b:
                p=b.bit_length()-1
                if p in piv: b^=piv[p]
                else: piv[p]=b; break
        if len(piv)==8: return r
def lin(rows,x): return np.array([sum(int(PAR[r&v])<<j for j,r in enumerate(rows)) for v in x])
bad=0; spread=[]
for s in rnd[:60]:
    A,B,C=gl(),gl(),gl(); t=lin(A,s[lin(B,X)^int(rng.integers(256))])^int(rng.integers(256)); u=t^lin([int(v) for v in rng.integers(0,256,8)],X)
    bad+= (NB(t)!=NB(s))+(NB(u)!=NB(s)); spread.append(abs(np.mean([comp(t)[1<<j] for j in range(8)])-np.mean([comp(s)[1<<j] for j in range(8)])))
print('invariance failures in 60 affine and 60 EA transforms:',bad,'; mean change of avg coordinate NL',round(float(np.mean(spread)),3))
from experiments.v2.ablation_v2 import fmap
g=(np.arange(200000)+0.5)/200000; lo=9
best=(9,0)
for v in g:
    x=np.full(12,v); f=[fmap(i,x,i,12) for i in range(12)]; d=max(f)-min(f)
    if d<best[0]: best=(d,v)
print('min over diagonal of max f - min f:',best)
k=np.arange(1,12); print('m_k(d=12) singular eps:',sorted({round(float(3/(4*np.sin(np.pi*q/12)**2)),4) if q%2==0 else round(float(3/(2*(1+2*np.sin(np.pi*q/12)**2))),4) for q in k}))
