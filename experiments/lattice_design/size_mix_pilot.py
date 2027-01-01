"""Exploratory pilot, 2027-01-01 (run by the AI assistant; not in the article, not pre-registered).
Do lattice size and map heterogeneity decide whether the exact binary64 orbit becomes periodic at strong coupling?
Sizes N = 4, 6, 8, 10, 12. Heterogeneous: 8 random subsets of the 12 maps per N (for N = 12: the paper's order and
8 random orders). Homogeneous: N logistic maps. eps = 0.7, 0.8, 0.9; 12 keys per lattice and eps; cycles within 2e5
steps (the article's test uses 1000 keys and 1e6 steps). Key collisions are NOT tested. Seed 20270101."""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT)
from experiments.v2.weak_keys import brent_only, step_eps, key_state, batch_keys
EPS=[0.7,0.8,0.9]; NK=12; TOTAL=200_000
def spread(x0,m,eps):
    x=x0.copy(); xn=np.empty(len(m)); F=np.empty(len(m)); v=[]
    for t in range(1500):
        step_eps(x,F,xn,m,eps); x[:]=xn
        if t>=1000: v.append(x.max()-x.min())
    return float(np.median(v))
def task(a):
    kind,N,mids,eps=a; m=np.array(mids,dtype=np.int64); ks=batch_keys(NK,seed=20270101); cyc=0; sp=[]
    for k in ks:
        x0=key_state(k,N); cyc+=brent_only(x0.copy(),m,eps,TOTAL)[0]>0; sp.append(spread(x0,m,eps))
    return kind,N,tuple(mids),eps,cyc,float(np.median(sp))
def main():
    t0=time.time(); rng=np.random.default_rng(20270101); L=[]
    for N in (4,6,8,10): L+=[('het',N,sorted(rng.choice(12,N,replace=False).tolist())) for _ in range(8)]
    L.append(('het-paper',12,list(range(12)))); L+=[('het',12,rng.permutation(12).tolist()) for _ in range(8)]
    L+=[('homog',N,[0]*N) for N in (4,6,8,10,12)]
    with ProcessPoolExecutor(8) as ex: R=list(ex.map(task,[(k,N,m,e) for k,N,m in L for e in EPS]))
    print(f'{"lattice":10s} {"N":>3s} {"eps":>4s} {"lattices":>8s} {"with any cycling key":>21s} {"cycling keys":>13s} {"median node spread":>19s}')
    for kind,N in [('homog',n) for n in (4,6,8,10,12)]+[('het',n) for n in (4,6,8,10,12)]+[('het-paper',12)]:
        for e in EPS:
            r=[x for x in R if x[0]==kind and x[1]==N and x[3]==e]
            print(f'{kind:10s} {N:3d} {e:4.1f} {len(r):8d} {sum(x[4]>0 for x in r):21d} {sum(x[4] for x in r):6d}/{NK*len(r):<6d} {np.median([x[5] for x in r]):19.2e}')
    print(f'{time.time()-t0:.0f} s')
if __name__=='__main__': main()
