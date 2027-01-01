import json,os,numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from collections import Counter
H=os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman'],'mathtext.fontset':'stix','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7})
A=json.load(open(H+'/A.json')); B=json.load(open(H+'/B_summary.json')); R=np.array(json.load(open(H+'/random_ref.json')))[:,0]; N=json.load(open(H+'/nlb.json'))
fig,ax=plt.subplots(1,3,figsize=(7.16,2.3),gridspec_kw=dict(width_ratios=[1.1,.9,1.15],wspace=.38))
a=ax[0]; C={4:'#D55E00',8:'#009E73',12:'#0072B2'}; e=np.linspace(.005,.93,500)
for d,c in C.items():
    k=np.arange(1,d); m=np.abs(1-e[:,None]+(e[:,None]/3)*(2*np.cos(2*np.pi*k/d)+(-1.)**k)).max(1); a.plot(e,A['L_f']+np.log(np.maximum(m,1e-3)),color=c,lw=1.6)
    for r in A['rows']:
        if r['d']!=d: continue
        s=r['sync']==r['n']; near=abs(r['transverse'])<.05; a.plot(r['eps'],r['transverse'],'o',ms=4.6,mec='#777' if near else c,mfc='#bbb' if near else (c if s else 'white'),mew=1.1,zorder=3)
a.axhline(0,color='#333',lw=.8); a.set_ylim(-1.35,.85); a.set_xlim(0,.95); a.text(.02,-.06,'synchronizes\nbelow this line',fontsize=7,color='#333',va='top')
a.text(.93,.45,'$d=12$',color=C[12],ha='right',fontsize=8); a.text(.81,-.2,'$d=8$',color=C[8],ha='center',fontsize=8,va='top'); a.text(.50,-.72,'$d=4$',color=C[4],ha='right',fontsize=8)
a.set_xlabel(r'coupling strength $\varepsilon$'); a.set_ylabel('largest transverse exponent')
b=ax[1]; D=[4,6,8,10,12]
for kind,c,mk,dx,lab in (('mixed','#0072B2','o',-.16,'different maps (40 per size)'),('ident','#D55E00','D',.16,'identical maps (6 per size)')):
    y=np.array([100*B[f'{kind}{d}']['f']/B[f'{kind}{d}']['n'] for d in D]); ci=100*np.array([B[f'{kind}{d}']['ci'] for d in D]); x=np.array(D)+dx
    b.errorbar(x,y,yerr=[y-ci[:,0],ci[:,1]-y],fmt=mk,ls='-' if kind=='mixed' else 'none',color=c,ms=4.4,lw=1.6,elinewidth=.9,capsize=2,label=lab)
b.set_ylim(0,102); b.set_yticks([0,25,50,75,100]); b.set_xticks(D); b.set_xlabel('number of maps $d$'); b.set_ylabel('lattices with weak keys (%)'); b.legend(frameon=False,fontsize=6.8,loc='lower left',bbox_to_anchor=(-.02,.99),handlelength=1.4,borderaxespad=0)
c=ax[2]; v,n=np.unique(R,return_counts=True); c.bar(v,100*n/n.sum(),width=.2,color='#c9c9c9',zorder=1); c.text(108.75,37,'10 000 random\npermutations',fontsize=7,color='#555',ha='left',va='bottom')
for x,k in Counter(N['published']).items():
    for j in range(k): c.plot(x,2.4+4.1*j,'o',ms=4.3,color='#D55E00',mec='white',mew=.6,zorder=3)
c.text(109.3,6.5,'published designs',color='#D55E00',fontsize=7,ha='left'); m=N['batch']
c.errorbar([np.mean(m)],[24],xerr=[[np.mean(m)-min(m)],[max(m)-np.mean(m)]],fmt='s',color='#0072B2',ms=4.6,capsize=2.5,lw=1.4,zorder=4); c.text(np.mean(m)+.1,27,'proposed, 300 keys',color='#0072B2',fontsize=7,ha='center')
c.axvline(112,color='#333',lw=.9,ls='--'); c.text(111.9,48,'AES',fontsize=7,ha='right',color='#333'); c.set_xlim(107,112.4); c.set_ylim(0,53); c.set_xticks(range(107,113)); c.set_xlabel(r'basis nonlinearity $\mathrm{NL}_{\mathrm{B}}$'); c.set_ylabel('random permutations (%)')
for x,l in zip(ax,'abc'): x.text(-.24,1.1,f'({l})',transform=x.transAxes,fontsize=9,fontweight='bold')
fig.savefig(H+'/fig_theory.png',dpi=400,bbox_inches='tight',pad_inches=.03)
