"""Reference distribution of NL_B over 10,000 uniformly random permutations (seed 20270103), 4 processes."""
import os,sys,json,numpy as np
from concurrent.futures import ProcessPoolExecutor
HERE=os.path.dirname(os.path.abspath(__file__)); X=np.arange(256); PAR=np.array([bin(i).count('1')&1 for i in range(256)]); H=(1-2*PAR[np.bitwise_and.outer(X,X)]).astype(np.float32)
def nb(s):
    nl=128-np.abs((1-2*PAR[np.bitwise_and.outer(X,s)]).astype(np.float32)@H).max(1)/2
    piv={}; g=[]
    for b in sorted(range(1,256),key=lambda b:(-nl[b],b)):
        r=b
        while r:
            p=r.bit_length()-1
            if p in piv: r^=piv[p]
            else: piv[p]=r; g.append(nl[b]); break
        if len(g)==8: break
    return float(np.mean(g)),float(np.mean([nl[1<<j] for j in range(8)])),float(nl[1:].min())
def job(k):
    rng=np.random.default_rng([20270103,k]); return [nb(rng.permutation(256)) for _ in range(2500)]
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex: R=np.array(sum(ex.map(job,range(4)),[]))
    json.dump(R.tolist(),open(HERE+'/random_ref.json','w'))
    for n,c in zip(('NL_B','avg coord','NLv'),R.T): print(n,'mean %.3f min %.2f max %.2f  quantiles 0.5%%/2.5%%/50%%/97.5%%/99.5%%'%(c.mean(),c.min(),c.max()),np.quantile(c,[.005,.025,.5,.975,.995]))
    for v in (108.0,108.25,108.5,109.0,109.75,111.75): print('share of random permutations with NL_B >=',v,(R[:,0]>=v).mean())
