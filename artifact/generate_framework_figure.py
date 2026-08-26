#!/usr/bin/env python3
from pathlib import Path
import os, shutil
import numpy as np
import matplotlib as mpl
mpl.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.family':'serif','font.size':6.2})
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle

HERE=Path(__file__).resolve().parent
BUNDLE=HERE.parent
OUT=HERE/'figures'; OUT.mkdir(parents=True,exist_ok=True)
explicit=os.environ.get('CFEM_PAPER_SOURCE')
if explicit: PAPER_SOURCE=Path(explicit).resolve()
elif (BUNDLE/'paper-source').is_dir(): PAPER_SOURCE=BUNDLE/'paper-source'
elif (BUNDLE/'source').is_dir(): PAPER_SOURCE=BUNDLE/'source'
else: PAPER_SOURCE=None

fig,axs=plt.subplots(1,3,figsize=(3.35,1.28))
# Grid LP
ax=axs[0]
for i in range(3):
 for j in range(3): ax.add_patch(Rectangle((i,j),1,1,fill=False,lw=.45,edgecolor='0.55'))
ax.add_patch(Rectangle((1,1),1,1,facecolor='0.85',edgecolor='0.2',lw=.7))
ax.add_patch(Rectangle((2,1),1,1,facecolor='0.55',edgecolor='0.2',lw=.7))
ax.annotate('',xy=(2.03,1.5),xytext=(1.97,1.5),arrowprops=dict(arrowstyle='<->',lw=.65))
ax.text(2.0,1.66,r'$\delta\!\to\!0$',ha='center',fontsize=6)
ax.set_title('(a) Grid-LP',fontweight='bold',fontsize=7)
ax.text(1.5,-.18,'fixed boundary jump',ha='center',fontsize=5.7)
ax.set_xlim(-.05,3.05); ax.set_ylim(-.34,3.05); ax.set_aspect('equal'); ax.axis('off')
# AIPO
ax=axs[1]
ax.add_patch(Rectangle((0,0),3,3,fill=False,lw=.7,edgecolor='0.25'))
for p in [(0,0),(3,0),(0,3),(3,3)]: ax.add_patch(Circle(p,.08,color='black'))
ax.add_patch(Circle((1.72,1.25),.055,color='0.25'))
for p in [(0,0),(3,0),(0,3),(3,3)]: ax.plot([p[0],1.72],[p[1],1.25],lw=.45,ls='--',color='0.5')
ax.text(1.5,2.36,'geometric scores',ha='center',fontsize=6)
ax.text(1.5,1.94,r'$s_k=\prod_v z_{v,k}^{w_v}$',ha='center',fontsize=6.2)
ax.text(1.5,1.52,r'normalize $s/\sum_j s_j$',ha='center',fontsize=5.8)
ax.set_title('(b) AIPO',fontweight='bold',fontsize=7)
ax.text(1.5,-.18,'smooth score interpolation',ha='center',fontsize=5.7)
ax.set_xlim(-.15,3.15); ax.set_ylim(-.34,3.08); ax.set_aspect('equal'); ax.axis('off')
# CFEM
ax=axs[2]
tri1=np.array([[0,0],[3,0],[3,3]]); tri2=np.array([[0,0],[3,3],[0,3]])
ax.add_patch(Polygon(tri1,facecolor='0.86',edgecolor='0.2',lw=.7))
ax.add_patch(Polygon(tri2,facecolor='0.96',edgecolor='0.2',lw=.7))
for p in [(0,0),(3,0),(3,3),(0,3)]: ax.add_patch(Circle(p,.08,color='black'))
ax.add_patch(Circle((1.72,1.25),.055,color='0.25'))
ax.text(1.48,2.35,r'$u_k=\sum_r\lambda_r z_{r,k}$',ha='center',fontsize=6.2,bbox=dict(facecolor='white',edgecolor='none',alpha=.82,pad=.5))
ax.text(1.48,1.88,r'$\|\nabla u_k\|_q\leq\varepsilon\min_r z_{r,k}$',ha='center',fontsize=5.6,bbox=dict(facecolor='white',edgecolor='none',alpha=.82,pad=.5))
ax.set_title('(c) CFEM',fontweight='bold',fontsize=7)
ax.text(1.5,-.18,'affine probabilities + cone',ha='center',fontsize=5.7)
ax.set_xlim(-.15,3.15); ax.set_ylim(-.34,3.08); ax.set_aspect('equal'); ax.axis('off')
fig.tight_layout(w_pad=.55)
fig.savefig(OUT/'framework.pdf',bbox_inches='tight')
fig.savefig(OUT/'framework.png',dpi=260,bbox_inches='tight')
if PAPER_SOURCE is not None:
 (PAPER_SOURCE/'figures').mkdir(parents=True,exist_ok=True)
 for name in ('framework.pdf','framework.png'): shutil.copy2(OUT/name,PAPER_SOURCE/'figures'/name)
 print('synchronized framework assets to',PAPER_SOURCE)
