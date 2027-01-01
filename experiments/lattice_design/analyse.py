import json,os,numpy as np
from collections import defaultdict
from scipy import stats
H=os.path.dirname(os.path.abspath(__file__)); R=[json.loads(l) for l in open(H+'/B.jsonl')]
def cp(k,n): return (0 if k==0 else stats.beta.ppf(.025,k,n-k+1), 1 if k==n else stats.beta.ppf(.975,k+1,n-k))
L=defaultdict(dict)
for r in R: L[(r['kind'],r['d'],r['i'])][r['eps']]=r
out={}
for kind in ('mixed','ident'):
    for d in (4,6,8,10,12):
        X=[v for k,v in L.items() if k[0]==kind and k[1]==d]; n=len(X); f=sum(any(v[e]['weak'] for e in (.7,.8,.9)) for v in X)
        per=[sum(v[e]['weak']>0 for v in X) for e in (.1,.7,.8,.9)]; keys=sum(v[e]['weak'] for v in X for e in (.7,.8,.9)); coll=sum(v[e]['coll']>0 for v in X for e in (.7,.8,.9)); cyc=sum(v[e]['cyc']>0 for v in X for e in (.7,.8,.9))
        out[f'{kind}{d}']=dict(n=n,f=f,ci=cp(f,n),per=per,weakkeys=keys,nkeys=30*n); print(kind,d,f'fail strong {f}/{n} = {f/n:.3f} CI [{cp(f,n)[0]:.3f},{cp(f,n)[1]:.3f}]','per eps .1/.7/.8/.9',per,'weak keys',f'{keys}/{30*n}','settings with collisions',coll,'cycles',cyc)
d=np.array([4,6,8,10,12.]); k=np.array([out[f'mixed{int(x)}']['f'] for x in d]); n=np.array([40]*5); p=k.sum()/n.sum()
T=((k-n*p)*d).sum(); V=p*(1-p)*((n*d*d).sum()-(n*d).sum()**2/n.sum()); z=T/np.sqrt(V); print('H1 trend z',z,'one-sided p',stats.norm.cdf(z))
a,b=out['mixed12'],out['ident12']; print('H2 Fisher one-sided p',stats.fisher_exact([[a['f'],a['n']-a['f']],[b['f'],b['n']-b['f']]],alternative='less')[1]); print('H3 mixed12 eps .1 failures',a['per'][0])
print('identical lattices that fail, by map:',{(k[1],k[2]):[e for e in (.1,.7,.8,.9) if v[e]['weak']] for k,v in L.items() if k[0]=='ident' and any(v[e]['weak'] for e in v)})
print('mixed 12 failures:',[(v[e]['mids'],e,v[e]['weak']) for k,v in L.items() if k[:2]==('mixed',12) for e in v if v[e]['weak']])
B=[json.loads(l) for l in open(H+'/../../results/v2/batch.jsonl')]; c=B[0]['constrained']; print(type(c), list(c)[:14] if isinstance(c,dict) else '')
json.dump(out,open(H+'/B_summary.json','w'),default=float)
