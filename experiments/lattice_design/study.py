"""Runs PROTOCOL.md. Usage: study.py A | B | report. Run by the AI assistant (Claude) on 2027-01-01."""
import os, sys, json, time, hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0,ROOT); HERE=os.path.dirname(os.path.abspath(__file__))
from experiments.v2.weak_keys import run_key, step_eps, key_state, batch_keys, N_ITER, N_OUT
from sbox12d import gen
from numba import njit
SEED=20270102; EPSA=[0.02,0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]; DA=[4,6,8,10,12,14,16]
DB=[4,6,8,10,12]; EPSB=[0.1,0.7,0.8,0.9]; IDENT=[0,3,4,5,6,10]
def mk(d,e): k=np.arange(1,d); return 1-e+(e/3)*(2*np.cos(2*np.pi*k/d)+(-1.0)**k)
@njit(cache=True)
def last_spread(x0,m,e,n):
    x=x0.copy(); xn=np.empty(len(m)); F=np.empty(len(m))
    for _ in range(n): step_eps(x,F,xn,m,e); x[:]=xn
    return x.max()-x.min()
@njit(cache=True)
def lyap_logistic(x,n):
    s=0.0
    for _ in range(1000): x=3.99*x*(1-x)
    for _ in range(n): s+=np.log(abs(3.99*(1-2*x))); x=3.99*x*(1-x)
    return s/n
def A():
    L=float(np.mean([lyap_logistic(x,2_000_000) for x in (0.1234,0.3217,0.7071)])); ks=batch_keys(40,seed=SEED); rows=[]
    for d in DA:
        m=np.zeros(d,dtype=np.int64)
        for e in EPSA:
            lam=L+float(np.log(np.abs(mk(d,e)).max())); sp=[last_spread(key_state(k,d),m,e,20000) for k in ks]
            rows.append(dict(d=d,eps=e,transverse=lam,sync=int(sum(s<1e-12 for s in sp)),n=len(sp),med=float(np.median(sp))))
    json.dump(dict(L_f=L,rows=rows),open(HERE+'/A.json','w'),indent=0)
def taskB(a):
    kind,i,mids,e=a; m=np.array(mids,dtype=np.int64); rec=[]
    for k in batch_keys(10,seed=SEED):
        s,h,cl,ca=run_key(key_state(k,len(m)),m,e,N_ITER,N_OUT,1_000_000); rec.append((hashlib.sha256(gen.ranking(s).tobytes()).hexdigest()[:16],f'{int(h):016x}',int(cl)))
    c=Counter((p,h) for p,h,_ in rec); cyc=sum(r[2]>0 for r in rec); weak=sum(r[2]>0 or c[r[:2]]>1 for r in rec)
    return dict(kind=kind,i=i,d=len(mids),mids=[int(x) for x in mids],eps=e,weak=weak,cyc=cyc,coll=sum(c[r[:2]]>1 for r in rec))
def B():
    rng=np.random.default_rng(SEED); J=[]
    for d in DB:
        for i in range(40):
            m=rng.permutation(12)[:d].tolist(); J+=[('mixed',i,m,e) for e in EPSB]
        J+=[('ident',i,[i]*d,e) for i in IDENT for e in EPSB]
    t=time.time(); J.sort(key=lambda j:-len(j[2]))
    with ProcessPoolExecutor(12) as ex, open(HERE+'/B.jsonl','w') as f:
        for r in ex.map(taskB,J,chunksize=4): f.write(json.dumps(r)+'\n')
    print('B done',len(J),f'{time.time()-t:.0f} s')
if __name__=='__main__': globals()[sys.argv[1]]()
