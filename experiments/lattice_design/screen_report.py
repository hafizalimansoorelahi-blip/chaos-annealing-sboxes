"""Analysis of PROTOCOL_SCREEN.md and its figure."""
import json,os,numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
H=os.path.dirname(os.path.abspath(__file__)); J=json.load(open(H+'/screen.json'))
v=np.array([np.min(x) if np.isfinite(x).all() else np.nan for x in J['le']]); prop=v[200]; v=v[:200]; acc=np.nan_to_num(v,nan=-9)>.1
W=[list(w.values()) for w in J['weak']]; f=np.array([any(w) for w in W]); wk=np.array([sum(w) for w in W])
a,af,r,rf=int(acc.sum()),int((acc&f).sum()),int((~acc).sum()),int((~acc&f).sum())
ub=1. if af==a else float(stats.beta.ppf(.95,af+1,a-af)); p=float(stats.fisher_exact([[af,a-af],[rf,r-rf]],alternative='less')[1])
o=dict(accepted=a,acc_fail=af,rejected=r,rej_fail=rf,ub=ub,p=p,weak_acc=int(wk[acc].sum()),weak_rej=int(wk[~acc].sum()),prop=float(prop),nan=int(np.isnan(v).sum()),fail=int(f.sum()),max_fail_value=float(np.nanmax(v[f])),zero_rule=[int((np.nan_to_num(v,nan=-9)>0).sum()),int(((np.nan_to_num(v,nan=-9)>0)&f).sum())])
json.dump(o,open(H+'/screen_summary.json','w')); print(o)
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman'],'mathtext.fontset':'stix','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7})
fig,x=plt.subplots(figsize=(3.45,1.95)); lo=-.6; b=np.arange(lo,.5001,.05); c=np.clip(np.nan_to_num(v,nan=-9),lo+.01,.49)
x.hist([c[~f],c[f]],bins=b,stacked=True,color=['#0072B2','#D55E00'],edgecolor='white',linewidth=.6,label=['no weak key','weak keys'])
x.axvline(.1,color='#333',ls='--',lw=.9); top=x.get_ylim()[1]*1.3; x.set_ylim(0,top); x.text(.09,top*.97,'rejected',ha='right',va='top',fontsize=7.5,color='#333'); x.text(.12,top*.97,'accepted',ha='left',va='top',fontsize=7.5,color='#333')
x.plot([prop],[top*.62],marker='v',color='#333',ms=5); x.text(.125,top*.67,'proposed lattice',fontsize=7.5,va='bottom',ha='left',color='#333')
x.set_xlabel('screening value (smallest of 15 largest Lyapunov exponents)'); x.set_ylabel('lattices'); x.set_xticks([-.6,-.4,-.2,0,.2,.4]); x.set_xticklabels([r'$\leq-0.6$','$-0.4$','$-0.2$','0','0.2','0.4']); x.legend(frameon=False,fontsize=7.5,loc='upper left',bbox_to_anchor=(0,.9),handlelength=1.1)
fig.savefig(H+'/fig_screen.png',dpi=400,bbox_inches='tight',pad_inches=.03)
