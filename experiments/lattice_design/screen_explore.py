"""Exploratory: does a short Lyapunov run predict weak keys of a lattice? Uses the finished Part B data (mixed lattices)."""
import json,os,sys,numpy as np,time
from concurrent.futures import ProcessPoolExecutor
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+'/../..')
from experiments.v2.weak_keys import lyap_eps,key_state,batch_keys
KEYS=5
def job(a):
    m,e=a; m=np.array(m,dtype=np.int64); return [float(lyap_eps(key_state(k,len(m)),m,e,2500,4000).max()) for k in batch_keys(KEYS,seed=777)]
if __name__=='__main__':
    t=time.time(); R=[r for r in map(json.loads,open(H+'/B.jsonl')) if r['kind']=='mixed' and r['eps']>.5]
    with ProcessPoolExecutor(12) as ex: L=list(ex.map(job,[(r['mids'],r['eps']) for r in R],chunksize=8))
    for r,l in zip(R,L): r['le']=l
    json.dump(R,open(H+'/screen_explore.json','w'))
    lo=np.array([min(r['le']) for r in R]); w=np.array([r['weak']>0 for r in R]); d=np.array([r['d'] for r in R])
    print(f'{time.time()-t:.0f} s; cells',len(R))
    for th in (0,.02,.05,.1,.15,.2,.3):
        p=lo>th; print(f'threshold {th:4.2f}: pass {p.sum():3d}, weak among passes {(w&p).sum():3d}; rejected {(~p).sum():3d}, of which weak {(w&~p).sum():3d} | d=12: pass {(p&(d==12)).sum()} weak {(w&p&(d==12)).sum()} rejected {(~p&(d==12)).sum()} weak {(w&~p&(d==12)).sum()}')
    print('largest min-LE among weak cells:',sorted(lo[w])[-8:])
