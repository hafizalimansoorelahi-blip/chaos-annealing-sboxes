import os,numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman'],'mathtext.fontset':'stix'})
B,O,G='#0072B2','#D55E00','#333'
f=plt.figure(figsize=(7.16,1.75)); a=f.add_axes([0,0,.755,1]); a.set_xlim(0,5.4); a.set_ylim(0,1.75); a.axis('off')
T=[('512-bit key','SHAKE-256:\n12 words\nof 52 bits'),('Lattice of\n12 maps','2500 steps,\nportable\narithmetic'),('Ranking','256 samples\ngive a\npermutation'),('Stage 3:\nannealing','Walsh spectra\nand DU'),('Stage 4:\nconstrained\nannealing','output basis;\nNL and DU\nkept')]
w,g=.9,.17; x0=.05
for i,(h,s) in enumerate(T):
    x=x0+i*(w+g); a.add_patch(FancyBboxPatch((x,.5),w,1.02,boxstyle='round,pad=0,rounding_size=.05',fc='#EAF2F8',ec=B,lw=1)); a.text(x+w/2,1.45,h,ha='center',va='top',fontsize=8.2,fontweight='bold',linespacing=1.02); a.text(x+w/2,.56,s,ha='center',va='bottom',fontsize=7.6,color=G,linespacing=1.05)
    if i<4: a.annotate('',(x+w+g-.01,1.0),(x+w+.01,1.0),arrowprops=dict(arrowstyle='-|>',color=G,lw=1,shrinkA=0,shrinkB=0,mutation_scale=8))
c=[x0+i*(w+g)+w/2 for i in range(5)]
a.plot([c[1],c[1],c[4]],[.5,.27,.27],ls='--',color=B,lw=1)
for k in (3,4): a.annotate('',(c[k],.49),(c[k],.27),arrowprops=dict(arrowstyle='-|>',color=B,lw=1,shrinkA=0,shrinkB=0,mutation_scale=8))
a.text((c[1]+c[3])/2,.22,'continued orbit: swap positions and acceptance decisions',ha='center',va='top',fontsize=7.6,color=B); a.text(.0,1.73,'(a)',fontsize=9,fontweight='bold',va='top')
b=f.add_axes([.765,.0,.235,1]); b.set_aspect('equal'); b.axis('off'); b.set_xlim(-1.18,1.18); b.set_ylim(-1.2,1.2)
P=[(np.sin(2*np.pi*i/12),np.cos(2*np.pi*i/12)) for i in range(12)]
for i in range(6): b.plot(*zip(P[i],P[i+6]),ls='--',color=O,lw=.9,zorder=1)
for i in range(12): b.plot(*zip(P[i],P[(i+1)%12]),color=B,lw=1.4,zorder=1); b.plot(*P[i],'o',ms=13,mfc='white',mec=G,mew=.9,zorder=2); b.text(P[i][0],P[i][1]-.01,f'$x_{{{i+1}}}$',ha='center',va='center',fontsize=7.6,zorder=3)
f.text(.755,.99,'(b)',fontsize=9,fontweight='bold',va='top'); f.savefig(os.path.dirname(os.path.abspath(__file__))+'/fig_overview.png',dpi=400)
