"""Authors' check of the results that are new in the TCAS-I manuscript.

Run from the project root:   .venv\\Scripts\\python.exe ieee_std\\submission_TCAS-I\\authors_check\\check_new_results.py

It is separate code: it imports nothing from the project and uses the sine and arccosine of the C library, not the portable
functions of the generator. It therefore repeats the weak-key test with different arithmetic. Written with the help of an
AI assistant (Claude, Anthropic). It prints numbers; comparing them with the manuscript is the authors' work.
Needs numpy and numba. About 2 minutes. Output: output_new_results.txt next to this file.
"""
import json, math, hashlib, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from numba import njit
HERE=Path(__file__).resolve().parent; ROOT=next(p for p in HERE.parents if (p/'external/sboxes').is_dir()); SCREEN=next(q for q in (ROOT/'ieee_std/study/screen.json',ROOT/'experiments/lattice_design/screen.json') if q.exists()); EPS=(0.7,0.8,0.9); TP=2*math.pi

@njit
def f(i,x,nxt):                                  # the twelve maps of Section III-A; nxt is the state read by map 10
    if i==0: return 3.99*x*(1-x)
    if i==1: return 0.5*math.sin(math.pi*x)+0.5
    if i==2: return min(max(2.6*x-2.4*x*x*x,0.0),1.0)
    if i==3: return 2*x if x<0.5 else 2*(1-x)
    if i==4: return 0.5*(math.cos(3*math.acos(min(max(2*x-1,-1.0),1.0)))+1)
    if i==5: return (3.7*x)%1.0
    if i==6: return math.sqrt(abs(math.sin(math.pi*x)))
    if i==7: return (x+0.1-0.5/TP*math.sin(TP*x))%1.0
    if i==8:
        b=int(256*x)&255; r=((b>>1)|(b<<7))&255; l=((b<<1)|(b>>7))&255; return (r^(b|l))/256.0
    if i==9: return (3.7+0.29*math.sin(TP*nxt))*x*(1-x)
    if i==10: return (0.9/(x*x+0.15))%1.0
    b=int(256*x)&255; r=0
    for k in range(8): r|=((b>>k)&1)<<(7-k)
    return r/256.0
@njit
def step(x,m,e,F,y):
    d=len(m)
    for i in range(d): F[i]=f(m[i],x[i],x[(i+1)%d])
    for i in range(d): y[i]=min(max((1-e)*F[i]+e/3*(F[i-1]+F[(i+1)%d]+F[(i+d//2)%d]),1e-9),1-1e-9)
@njit
def cycle(x0,m,e,n):                             # Brent: cycle length of the exact binary64 state, 0 if none in n steps
    d=len(m); x=x0.copy(); F=np.empty(d); y=np.empty(d); t=x0.copy(); p=1; lam=1
    for _ in range(n):
        step(x,m,e,F,y); x[:]=y; same=True
        for i in range(d):
            if x[i]!=t[i]: same=False; break
        if same: return lam
        if lam==p: t[:]=x; p*=2; lam=0
        lam+=1
    return 0
@njit
def largest_le(x0,m,e,burn,n):                   # two-trajectory method (Benettin), not the Jacobian of the article
    d=len(m); x=x0.copy(); F=np.empty(d); y=np.empty(d); d0=1e-9; s=0.0
    for _ in range(burn): step(x,m,e,F,y); x[:]=y
    z=x+d0/math.sqrt(d); w=np.empty(d)
    for _ in range(n):
        step(x,m,e,F,y); step(z,m,e,F,w); x[:]=y; q=0.0
        for i in range(d): q+=(w[i]-x[i])**2
        q=math.sqrt(q)
        if q<1e-16: q=1e-16; w[:]=x+1e-16
        s+=math.log(q/d0)
        for i in range(d): z[i]=x[i]+(w[i]-x[i])*d0/q
    return s/n
def start(seed,k,d):
    h=hashlib.sha256(f'{seed}/{k}'.encode()).digest()+hashlib.sha256(f'{seed}/{k}/b'.encode()).digest()+hashlib.sha256(f'{seed}/{k}/c'.encode()).digest()
    return np.array([((int.from_bytes(h[8*i:8*i+8],'big')>>12)+0.5)/2**52 for i in range(d)])
def job(a):
    i,m=a; m=np.array(m,dtype=np.int64)
    return i,sum(cycle(start('check',k,12),m,e,1_000_000)>0 for k in range(4) for e in EPS),min(largest_le(start('le',k,12),m,e,2500,4000) for k in range(5) for e in EPS)

def nl_components(s):
    par=np.array([bin(i).count('1')&1 for i in range(256)]); X=np.arange(256); H=1-2*par[np.bitwise_and.outer(X,X)]
    return 128-np.abs((1-2*par[np.bitwise_and.outer(X,np.asarray(s))])@H).max(1)//2
def basis_nl(nl):
    span={0}; got=[]
    for b in sorted(range(1,256),key=lambda b:-nl[b]):
        if b not in span: got.append(nl[b]); span|={v^b for v in span}
        if len(got)==8: return float(np.mean(got))

def main():
    out=[]; say=lambda t='':(print(t,flush=True),out.append(t)); t0=time.time()
    say('1. Lemma 1: largest difference between the closed form and numerical eigenvalues, d = 4..24'); w=0
    for d in range(4,26,2):
        for e in np.linspace(.05,1,20):
            M=np.zeros((d,d))
            for i in range(d):
                M[i,i]+=1-e
                for j in (i-1,i+1,i+d//2): M[i,j%d]+=e/3
            c=[1.]+[1-4*e/3*math.sin(math.pi*k/d)**2 if k%2==0 else 1-2*e/3*(1+2*math.sin(math.pi*k/d)**2) for k in range(1,d)]; w=max(w,abs(np.sort(np.linalg.eigvalsh(M))-np.sort(c)).max())
    say(f'   {w:.1e}')
    say('2. Theorem 1: smallest spread of the twelve maps on the synchronous line, 200 000 points')
    say(f'   {min(np.ptp([f(i,s,s) for i in range(12)]) for s in (np.arange(200000)+.5)/200000):.4f}')
    say('3. Basis nonlinearity of the published S-boxes: file, NL(S), average of the coordinates, NL_B')
    for p in sorted((ROOT/'external/sboxes').glob('*.json')):
        nl=nl_components(json.load(open(p,encoding='utf-8'))['sbox']); say(f'   {p.stem:28s} {nl[1:].min():4d} {np.mean([nl[1<<j] for j in range(8)]):8.2f} {basis_nl(nl):8.2f}')
    say('4. Screening rule with separate code: the 200 validation lattices and the proposed one, 4 new keys, three coupling strengths, 10^6 steps (cycles only)')
    L=json.load(open(SCREEN))['lattices']; jobs=list(enumerate(L))+[(200,list(range(12)))]
    with ProcessPoolExecutor(8) as ex: R={i:(c,v) for i,c,v in ex.map(job,jobs,chunksize=4)}
    acc=[i for i in range(200) if R[i][1]>0.1]; rej=[i for i in range(200) if i not in acc]
    say(f'   accepted {len(acc)}, of which with a periodic orbit {sum(R[i][0]>0 for i in acc)}; rejected {len(rej)}, of which with a periodic orbit {sum(R[i][0]>0 for i in rej)}')
    J=json.load(open(SCREEN))['le']; ref=[i for i in range(200) if np.min(J[i])>0.1]
    say(f'   accepted here and in the article: {len(set(acc)&set(ref))} of {len(ref)}; accepted only here: {len(set(acc)-set(ref))}')
    say(f'   lattices accepted in the article with a periodic orbit here: {sum(R[i][0]>0 for i in ref)} of {len(ref)}')
    say(f'   proposed lattice: screening value {R[200][1]:.3f}, periodic orbits {R[200][0]} of 12 runs')
    say(f'Time: {time.time()-t0:.0f} s'); (HERE/'output_new_results.txt').write_text('\n'.join(out),encoding='utf-8')
if __name__=='__main__': main()
