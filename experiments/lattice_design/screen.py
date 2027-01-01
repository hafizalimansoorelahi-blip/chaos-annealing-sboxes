"""Runs PROTOCOL_SCREEN.md. Run by the AI assistant (Claude) on 2027-01-01."""
import json,os,sys,time,hashlib,numpy as np
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+'/../..')
from experiments.v2.weak_keys import run_key,lyap_eps,key_state,batch_keys,N_ITER,N_OUT
from sbox12d import gen
E=(.7,.8,.9)
def le(m): m=np.array(m,dtype=np.int64); return [[float(lyap_eps(key_state(k,len(m)),m,e,2500,4000).max()) for k in batch_keys(5,seed=777)] for e in E]
def test(a):
    i,m,e=a; m=np.array(m,dtype=np.int64); r=[]
    for k in batch_keys(10,seed=20270105):
        s,h,cl,_=run_key(key_state(k,len(m)),m,e,N_ITER,N_OUT,1_000_000); r.append((hashlib.sha256(gen.ranking(s).tobytes()).hexdigest(),int(h),int(cl)))
    c=Counter(x[:2] for x in r); return i,e,sum(x[2]>0 or c[x[:2]]>1 for x in r)
if __name__=='__main__':
    t=time.time(); rng=np.random.default_rng(20270104); used={tuple(r['mids']) for r in map(json.loads,open(H+'/B.jsonl')) if r['d']==12}|{tuple(range(12))}; L=[]
    while len(L)<200:
        m=tuple(int(x) for x in rng.permutation(12))
        if m not in used: used.add(m); L.append(m)
    with ProcessPoolExecutor(12) as ex:
        S=list(ex.map(le,L+[tuple(range(12))],chunksize=4)); json.dump(dict(lattices=L,le=S),open(H+'/screen_le.json','w'))
        W={}
        for i,e,w in ex.map(test,[(i,m,e) for i,m in enumerate(L) for e in E],chunksize=3): W.setdefault(i,{})[str(e)]=w
    json.dump(dict(lattices=L,le=S,weak=[W[i] for i in range(200)]),open(H+'/screen.json','w')); print(f'done {time.time()-t:.0f} s')
