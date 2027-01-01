"""Independent check of the theorems (own code, no project imports, pure definitions). Deterministic."""
import numpy as np, itertools, math
rng=np.random.default_rng(42); ok=True
# Theorem 1: closed form against numerical eigenvalues; inverse bound
worst=0; wb=0
for d in range(4,42,2):
    for e in np.linspace(.01,1,34):
        M=np.zeros((d,d))
        for i in range(d):
            M[i,i]+=1-e
            for j in (i-1,i+1,i+d//2): M[i,j%d]+=e/3
        c=[1.0]+[1-(4*e/3)*math.sin(math.pi*k/d)**2 if k%2==0 else 1-(2*e/3)*(1+2*math.sin(math.pi*k/d)**2) for k in range(1,d)]
        worst=max(worst,np.abs(np.sort(np.linalg.eigvalsh(M))-np.sort(c)).max())
        if e<.5: wb=max(wb,np.abs(np.linalg.inv(M)).sum(1).max()*(1-2*e))
        if d>=12: ok&= max(abs(x) for x in c[1:])>=2/3-1e-12
print('T1 largest eigenvalue error',worst,'| max ||M^-1||(1-2e) =',round(wb,6),'(must be <= 1) | C1 bound 2/3 holds:',ok)
# Theorem 2: osc(Mv) >= (1-2e) osc(v) on random and adversarial vectors
r=9
for _ in range(20000):
    d=int(rng.choice([4,6,8,10,12])); e=rng.uniform(.01,.49); v=rng.random(d) if rng.random()<.5 else rng.integers(0,2,d).astype(float)
    if np.ptp(v)==0: continue
    y=(1-e)*v+e/3*(np.roll(v,1)+np.roll(v,-1)+np.roll(v,d//2)); r=min(r,np.ptp(y)/((1-2*e)*np.ptp(v)))
print('T2 smallest ratio osc(Mv)/((1-2e)osc(v)) =',round(r,6),'(must be >= 1)')
# Theorem 3: brute force over ALL bases for n = 3 and n = 4
def nlb(S,n):
    N=1<<n; out=[0]*N
    for b in range(1,N):
        out[b]=N//2-max(abs(sum((-1)**((bin(b&S[x]).count('1')+bin(a&x).count('1'))&1) for x in range(N))) for a in range(N))//2
    return out
def indep(c):
    sp={0}
    for b in c:
        if b in sp: return False
        sp|={s^b for s in sp}
    return True
bad=0; cnt=0; gain=0
for n,t in ((3,60),(4,60)):
    for _ in range(t):
        S=rng.permutation(1<<n).tolist(); w=nlb(S,n); brute=max(sum(w[b] for b in c) for c in itertools.combinations(range(1,1<<n),n) if indep(c))
        g=[]; 
        for b in sorted(range(1,1<<n),key=lambda b:-w[b]):
            if len(g)<n and indep(g+[b]): g.append(b)
        h=[max(l for l in set(w[1:]) if math.log2(len(sp(l,w)))>=i) for i in range(1,n+1)] if False else None
        bad+=sum(w[b] for b in g)!=brute; cnt+=1; gain+=brute>sum(w[1<<j] for j in range(n))
print(f'T3 greedy = brute force over all bases: {cnt-bad} of {cnt} S-boxes; maximum above the standard basis in {gain}')
