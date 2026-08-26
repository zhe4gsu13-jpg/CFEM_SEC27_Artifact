#!/usr/bin/env python3
from __future__ import annotations
import json, math, os, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
BUNDLE=HERE.parent
R=HERE/'results'
F=HERE/'figures'; T=HERE/'paper_tables'
F.mkdir(exist_ok=True); T.mkdir(exist_ok=True)
explicit=os.environ.get('CFEM_PAPER_SOURCE')
if explicit:
    PAPER_SOURCE=Path(explicit).resolve()
elif (BUNDLE/'paper-source').is_dir():
    PAPER_SOURCE=BUNDLE/'paper-source'
elif (BUNDLE/'source').is_dir():
    PAPER_SOURCE=BUNDLE/'source'
else:
    PAPER_SOURCE=None

plt.rcParams.update({
    'font.size': 8,
    'axes.labelsize': 8,
    'axes.titlesize': 8.5,
    'legend.fontsize': 7,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'figure.dpi': 180,
})

primary=pd.read_csv(R/'primary_results.csv')
primary['label']=primary.method.replace({'CFEM-8':'CFEM','AIPO':'AIPO-Cert','AIPO-R':'AIPO-Full','Grid-LP':'Grid-LP'})
privacy=pd.read_csv(R/'privacy_results.csv')
privacy['label']=privacy.method.replace({'AIPO':'AIPO-Cert','AIPO-R':'AIPO-Full'})
ab=pd.read_csv(R/'revision_ablation.csv')
proj=pd.read_csv(R/'revision_projective_audits.csv')
tri=pd.read_csv(R/'revision_triangulation.csv')
exact=pd.read_csv(R/'revision_exact_cone.csv')
fault=pd.read_csv(R/'revision_fault_injection.csv')
boundary=pd.read_csv(R/'revision_boundary_inference.csv')
outs=pd.read_csv(R/'revision_output_scaling.csv')
scaling=pd.read_csv(R/'scaling_results.csv')
runtime=pd.read_csv(R/'runtime_repeats.csv')
peak=pd.read_csv(R/'revision_peak_memory.csv') if (R/'revision_peak_memory.csv').exists() else None

# ---- Figure 1: utility ----
styles={
    'CFEM':dict(marker='o',linestyle='-',linewidth=1.4),
    'AIPO-Cert':dict(marker='s',linestyle='--',linewidth=1.1),
    'RMP':dict(marker='^',linestyle='-.',linewidth=1.0),
    'AIPO-Full':dict(marker='x',linestyle=':',linewidth=1.0),
    'Grid-LP':dict(marker='d',linestyle=(0,(1,1)),linewidth=0.9),
}
fig,axs=plt.subplots(1,3,figsize=(7.0,2.05),sharex=True)
for ax,name in zip(axs,['grid','corridor','bridges']):
    d=primary[(primary.metric_p==2)&(primary.benchmark==name)]
    for m in ['CFEM','AIPO-Cert','RMP','AIPO-Full','Grid-LP']:
        q=d[d.label==m].sort_values('epsilon')
        ax.plot(q.epsilon,q.utility,color='black',markersize=3.2,label=m,**styles[m])
    ax.set_title(name.capitalize())
    ax.set_xlabel(r'$\varepsilon$ (km$^{-1}$)')
    ax.grid(True,axis='y',linewidth=.25,alpha=.5)
axs[0].set_ylabel('Expected service loss (km)')
handles,labels=axs[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='upper center',ncol=5,frameon=False,bbox_to_anchor=(.5,1.02))
fig.tight_layout(rect=(0,0,1,.88),w_pad=.7)
fig.savefig(F/'utility_primary.pdf',bbox_inches='tight')
fig.savefig(F/'utility_primary.png',bbox_inches='tight')
plt.close(fig)

# ---- Figure 2: ablation and projective audit ----
p2=ab[ab.metric_p==2]
piv=p2.pivot_table(index=['benchmark','epsilon'],columns='method',values='utility')
fig,axs=plt.subplots(1,2,figsize=(7.0,2.15))
methods=['CFEM-Half','AIPO-Cert','CFEM-Box','AIPO-Full']
markers=['o','s','^','x']
linestyles=['-','--','-.',':']
for m,marker,ls in zip(methods,markers,linestyles):
    values=[]; lo=[]; hi=[]; xs=[]
    for eps in [0.4,0.8,1.6]:
        if m not in piv.columns: continue
        q=(piv[m]/piv['CFEM']-1)*100
        q=q.xs(eps,level='epsilon').dropna() if eps in q.index.get_level_values('epsilon') else pd.Series(dtype=float)
        if len(q):
            xs.append(eps); values.append(q.mean());lo.append(q.mean()-q.min());hi.append(q.max()-q.mean())
    if xs:
        axs[0].errorbar(xs,values,yerr=np.array([lo,hi]),color='black',marker=marker,linestyle=ls,
                        markersize=3.5,capsize=2,linewidth=1,label=m)
axs[0].axhline(0,color='black',linewidth=.5)
axs[0].set_xlabel(r'$\varepsilon$ (km$^{-1}$)')
axs[0].set_ylabel('Loss relative to CFEM (%)')
axs[0].set_title('Mechanism ablations (mean and range)')
axs[0].grid(True,axis='y',linewidth=.25,alpha=.5)
axs[0].legend(frameon=False,ncol=2,loc='best')

for i,(m,mark) in enumerate([('AIPO-Cert','o'),('AIPO-Full','x')]):
    q=proj[proj.method==m]
    x=np.full(len(q),i,dtype=float)+np.linspace(-.08,.08,len(q))
    axs[1].scatter(x,q.projective_ratio,s=11,marker=mark,facecolors='none' if mark=='o' else 'black',edgecolors='black' if mark=='o' else None,linewidths=.7)
    axs[1].plot([i-.18,i+.18],[q.projective_ratio.mean()]*2,color='black',linewidth=1.4)
axs[1].axhline(1,color='black',linestyle='--',linewidth=.7,label='target')
axs[1].set_xticks([0,1],['AIPO-Cert','AIPO-Full'])
axs[1].set_ylabel(r'Projective certificate $\widehat\varepsilon/\varepsilon$')
axs[1].set_title('Normalization-invariant AIPO audit')
axs[1].set_ylim(.85,2.15)
axs[1].grid(True,axis='y',linewidth=.25,alpha=.5)
fig.tight_layout(w_pad=1.1)
fig.savefig(F/'ablation_projective.pdf',bbox_inches='tight')
fig.savefig(F/'ablation_projective.png',bbox_inches='tight')
plt.close(fig)

# ---- Figure 3: boundary security ----
fig,axs=plt.subplots(1,2,figsize=(7.0,2.15))
for m,marker,ls in [('CFEM','o','-'),('AIPO-Cert','s','--'),('AIPO-Full','x',':'),('Grid-LP','d','-.')]:
    q=boundary[boundary.method==m].sort_values('delta_km')
    y = q.clipped_max_ppr_1e-300 if m == 'Grid-LP' else q.max_ppr
    label = 'Grid-LP (clipped; exact infinity)' if m == 'Grid-LP' else m
    axs[0].loglog(q.delta_km,y,color='black',marker=marker,linestyle=ls,markersize=3,label=label)
    axs[1].semilogx(q.delta_km,q.max_bayes_success,color='black',marker=marker,linestyle=ls,markersize=3,label=label)
axs[0].axhline(.8,color='black',linewidth=.6,linestyle=(0,(2,2)))
axs[0].set_xlabel(r'Cross-boundary separation $\delta$ (km)')
axs[0].set_ylabel(r'Maximum PPR (km$^{-1}$)')
axs[0].set_title(r'Local privacy loss (Grid-LP exact $\infty$)')
axs[0].grid(True,which='both',linewidth=.25,alpha=.5)
axs[1].axhline(.5,color='black',linewidth=.6,linestyle=(0,(2,2)))
axs[1].set_xlabel(r'Cross-boundary separation $\delta$ (km)')
axs[1].set_ylabel('Worst pairwise Bayes success')
axs[1].set_title('Equal-prior inference attack')
axs[1].grid(True,which='both',linewidth=.25,alpha=.5)
handles,labels=axs[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(.5,1.03))
fig.tight_layout(rect=(0,0,1,.88),w_pad=1.0)
fig.savefig(F/'boundary_security.pdf',bbox_inches='tight')
fig.savefig(F/'boundary_security.png',bbox_inches='tight')
plt.close(fig)

# ---- Figure 4: scaling ----
fig,axs=plt.subplots(1,2,figsize=(7.0,2.2))
for m,marker,ls,label in [('CFEM-8','o','-','CFEM'),('AIPO','s','--','AIPO-Cert')]:
    q=scaling[scaling.method==m].sort_values('mesh_n')
    axs[0].plot(q.mesh_n,q.total_seconds,color='black',marker=marker,linestyle=ls,markersize=3.5,label=label)
axs[0].set_xscale('log',base=2)
axs[0].set_yscale('log')
axs[0].set_xticks([2,4,8,16],['2','4','8','16'])
axs[0].set_xlabel('Cells per axis')
axs[0].set_ylabel('End-to-end optimization time (s)')
axs[0].set_title(r'Mesh scaling ($K=16$, Corridor)')
axs[0].grid(True,which='both',linewidth=.25,alpha=.5)
axs[0].legend(frameon=False)
for m,marker,ls in [('CFEM','o','-'),('AIPO-Cert','s','--')]:
    q=outs[outs.method==m].sort_values('outputs')
    axs[1].plot(q.outputs,1e3*q.total_seconds,color='black',marker=marker,linestyle=ls,markersize=3.5,label=m+' optimize')
    axs[1].plot(q.outputs,1e3*q.online_median_seconds_100k,color='black',marker=marker,linestyle=':',markersize=3,label=m+' release 100k (ms)')
axs[1].set_xlabel('Output alphabet size $K$')
axs[1].set_ylabel('Time (ms)')
axs[1].set_title(r'Output scaling ($4\times4$ mesh, Corridor)')
axs[1].grid(True,axis='y',linewidth=.25,alpha=.5)
axs[1].legend(frameon=False,fontsize=6.3)
fig.tight_layout(w_pad=1.0)
fig.savefig(F/'scaling.pdf',bbox_inches='tight')
fig.savefig(F/'scaling.png',bbox_inches='tight')
plt.close(fig)

# ---- Figure 5: exact cone and triangulation ----
fig,axs=plt.subplots(1,2,figsize=(7.0,2.15))
poly=exact[exact.method.str.startswith('CFEM-Poly')].copy()
poly['facets']=poly.method.str.extract(r'Poly(\d+)').astype(int)
g=poly.groupby('facets').relative_utility_gap.agg(['mean','min','max'])*100
axs[0].errorbar(g.index,g['mean'],yerr=np.vstack((g['mean']-g['min'],g['max']-g['mean'])),color='black',marker='o',linestyle='-',capsize=2,markersize=3.5)
axs[0].set_xscale('log',base=2)
axs[0].set_xticks(g.index,g.index.astype(str))
axs[0].set_xlabel('Polygon facets')
axs[0].set_ylabel('Loss above exact-cone reference (%)')
axs[0].set_title('Certified cone approximation (9 conditions)')
axs[0].grid(True,axis='y',linewidth=.25,alpha=.5)

tri2=tri.copy(); best=tri2.groupby(['benchmark','epsilon']).utility.transform('min');tri2['rel']=(tri2.utility/best-1)*100
for name,marker in [('grid','o'),('corridor','s'),('bridges','^')]:
    q=tri2[tri2.benchmark==name]
    order=['slash','backslash','checkerboard']
    vals=[float(q[q.orientation==o].rel.iloc[0]) for o in order]
    axs[1].plot(range(3),vals,color='black',marker=marker,linestyle='-',markersize=3.5,label=name.capitalize())
axs[1].set_xticks(range(3),['/ diagonal','\\ diagonal','checkerboard'])
axs[1].set_ylabel('Loss above best triangulation (%)')
axs[1].set_title(r'Triangulation sensitivity ($\varepsilon=0.8$)')
axs[1].grid(True,axis='y',linewidth=.25,alpha=.5)
axs[1].legend(frameon=False)
fig.tight_layout(w_pad=1.0)
fig.savefig(F/'numerical_sensitivity.pdf',bbox_inches='tight')
fig.savefig(F/'numerical_sensitivity.png',bbox_inches='tight')
plt.close(fig)

# ---- Figure 6: fault injection ----
selected=['float64-baseline','float32-raw','float32-renorm','round-6','round-4','round-3','clip-0.05','single-vertex-x1.001','single-vertex-x1.01']
q=fault.set_index('variant').loc[selected].reset_index()
finite=np.isfinite(q.audit_ratio.to_numpy())
excess=1000*(q.audit_ratio.to_numpy()-1.0)
plot_values=np.where(finite,excess,0.0)
accepted=q['certified_1e-10'].astype(bool).to_numpy()
fig,ax=plt.subplots(figsize=(7.0,2.35))
bars=ax.bar(np.arange(len(q)),plot_values,facecolor='white',edgecolor='black',linewidth=.8)
for bar,ok in zip(bars,accepted):
    if not ok: bar.set_hatch('///')
ax.axhline(0,color='black',linestyle='--',linewidth=.8)
clip_idx=int(np.where(q.variant.to_numpy()=='clip-0.05')[0][0])
ax.annotate('support fail / $\\infty$',xy=(clip_idx,0),xytext=(clip_idx,30),ha='center',va='center',fontsize=7,
            arrowprops=dict(arrowstyle='-|>',lw=.7,color='black'))
raw_idx=int(np.where(q.variant.to_numpy()=='float32-raw')[0][0])
ax.annotate('normalization fail',xy=(raw_idx,plot_values[raw_idx]),xytext=(raw_idx,18),ha='center',fontsize=7,
            arrowprops=dict(arrowstyle='-|>',lw=.7,color='black'))
ax.set_xticks(np.arange(len(q)),q.variant,rotation=32,ha='right')
ax.set_ylabel(r'$10^3(\widehat\varepsilon/\varepsilon-1)$')
ax.set_title('Post-serialization verification: margin and semantic failures')
ax.set_ylim(-5,50)
ax.grid(True,axis='y',linewidth=.25,alpha=.5)
fig.tight_layout()
fig.savefig(F/'fault_injection.pdf',bbox_inches='tight')
fig.savefig(F/'fault_injection.png',bbox_inches='tight')
plt.close(fig)

# ---- LaTeX tables ----
def esc(s):
    return str(s).replace('_','\\_').replace('%','\\%')

BR = r'\\'

# Benchmark table.
bench=r'''\begin{tabular}{lrrrr}
\toprule
Network & Fine nodes & $K$ & $V$ & $|\mathcal{T}_h|$ \\
\midrule
Grid & 169 & 16 & 49 & 72 \\
Corridor & 169 & 16 & 49 & 72 \\
Bridges & 169 & 16 & 49 & 72 \\
\bottomrule
\end{tabular}
'''
(T/'benchmark.tex').write_text(bench)

# Main summary by metric.
lines=[r'\begin{tabular}{llrrr}',r'\toprule',
       'Metric & Comparator & Mean & Min & Max ' + BR,
       r' & & \multicolumn{3}{c}{loss excess over CFEM (\%)} ' + BR,
       r'\midrule']
for p,label in [(2,r'$\ell_2$'),(1,r'$\ell_1$')]:
    d=primary[primary.metric_p==p].pivot_table(index=['benchmark','epsilon'],columns='label',values='utility')
    for m in ['AIPO-Cert','RMP','EM']:
        rel=(d[m]/d['CFEM']-1)*100
        lines.append(f'{label} & {m} & {rel.mean():.2f} & {rel.min():.2f} & {rel.max():.2f} ' + BR)
    lines.append(r'\addlinespace')
lines += [r'\bottomrule',r'\end{tabular}']
(T/'main_summary.tex').write_text('\n'.join(lines)+'\n')

# Ablation at p2 eps .8.
d=ab[(ab.metric_p==2)&np.isclose(ab.epsilon,.8)].pivot_table(index='benchmark',columns='method',values='utility')
lines=[r'\begin{tabular}{lrrrrr}',r'\toprule',
       r'Benchmark & CFEM & CFEM-Half & CFEM-Box & AIPO-Cert & AIPO-Full$^\dagger$ ' + BR,
       r'\midrule']
for name in ['grid','corridor','bridges']:
    row=d.loc[name]
    lines.append(f'{name.capitalize()} & {row["CFEM"]:.3f} & {row["CFEM-Half"]:.3f} & {row["CFEM-Box"]:.3f} & {row["AIPO-Cert"]:.3f} & {row["AIPO-Full"]:.3f} ' + BR)
lines += [r'\bottomrule',r'\end{tabular}']
(T/'ablation.tex').write_text('\n'.join(lines)+'\n')

# Runtime table using repeats.
rt=runtime.copy()
rt['label']=rt.method.replace({'AIPO':'AIPO-Cert'})
agg=rt.groupby(['benchmark','label']).total_seconds.agg(['mean','std']).reset_index()
lines=[r'\begin{tabular}{lrrr}',r'\toprule','Benchmark & CFEM & AIPO-Cert & Grid-LP ' + BR,r'\midrule']
for name in ['grid','corridor','bridges']:
    vals=[]
    for m in ['CFEM','AIPO-Cert','Grid-LP']:
        rr=agg[(agg.benchmark==name)&(agg.label==m)].iloc[0]
        vals.append(f'{rr["mean"]:.3f}$\\pm${rr["std"]:.3f}')
    lines.append(f'{name.capitalize()} & '+ ' & '.join(vals)+' ' + BR)
lines += [r'\bottomrule',r'\end{tabular}']
(T/'runtime.tex').write_text('\n'.join(lines)+'\n')

# Exact cone summary.
g=poly.groupby('facets').relative_utility_gap.agg(['mean','max'])*100
lines=[r'\begin{tabular}{rrrr}',r'\toprule','Facets & Mean gap (\\%) & Max gap (\\%) & Mean time (s) ' + BR,r'\midrule']
for facets,row in g.iterrows():
    t=poly[poly.facets==facets].total_seconds.mean()
    lines.append(f'{facets} & {row["mean"]:.4f} & {row["max"]:.4f} & {t:.3f} ' + BR)
lines += [r'\bottomrule',r'\end{tabular}']
(T/'exact_cone.tex').write_text('\n'.join(lines)+'\n')

# Fault table selected.
sel=['float64-baseline','float32-raw','float32-renorm','round-6','round-4','clip-0.05','single-vertex-x1.001']
q=fault.set_index('variant').loc[sel]
lines=[r'\begin{tabular}{lrrc}',r'\toprule',r'Variant & Row-sum error & $\widehat\varepsilon/\varepsilon$ & Accepted ' + BR,r'\midrule']
for name,row in q.iterrows():
    lines.append(f'{esc(name)} & {row.row_sum_error:.1e} & {row.audit_ratio:.6f} & {"yes" if row["certified_1e-10"] else "no"} ' + BR)
lines += [r'\bottomrule',r'\end{tabular}']
(T/'fault.tex').write_text('\n'.join(lines)+'\n')

# Output scaling table.
lines=[r'\begin{tabular}{rrrrrr}',r'\toprule','$K$ & CFEM vars & CFEM constr. & CFEM solve (s) & AIPO solve (s) & CFEM 100k releases (ms) ' + BR,r'\midrule']
for k in [4,9,16,25]:
    c=outs[(outs.outputs==k)&(outs.method=='CFEM')].iloc[0]
    a=outs[(outs.outputs==k)&(outs.method=='AIPO-Cert')].iloc[0]
    lines.append(f'{k} & {int(c.variables)} & {int(c.inequalities)} & {c.total_seconds:.3f} & {a.total_seconds:.3f} & {1000*c.online_median_seconds_100k:.2f} ' + BR)
lines += [r'\bottomrule',r'\end{tabular}']
(T/'output_scaling.tex').write_text('\n'.join(lines)+'\n')

# Macros from genuinely measured results.
summary=json.loads((R/'revision_summary.json').read_text())
macros={
 'AIPOCertMeanExcess':summary['AIPO-Cert_mean_excess_pct'],
 'CFEMHalfMeanExcess':summary['CFEM-Half_mean_excess_pct'],
 'CFEMBoxMeanExcess':summary['CFEM-Box_mean_excess_pct'],
 'TriangulationMaxSpread':summary['triangulation_max_spread_pct'],
 'PolySixteenMeanGap':summary['poly16_mean_gap_pct'],
 'PolySixteenMaxGap':summary['poly16_max_gap_pct'],
 'GridBoundarySupportMismatches':summary['grid_boundary_support_mismatches_at_1e-6'],
 'GridBoundaryClippedPPR':summary['grid_boundary_clipped_max_ppr_1e-300_at_1e-6'],
}
if peak is not None:
    grid_peak=peak[peak.network=='grid'].groupby('method').peak_rss_mib.agg(['mean','std'])
    for method,prefix in [('CFEM','CFEM'),('AIPO-Cert','AIPOCert'),('Grid-LP','GridLP')]:
        macros[prefix+'PeakRSSMean']=float(grid_peak.loc[method,'mean'])
        macros[prefix+'PeakRSSStd']=float(grid_peak.loc[method,'std'])
lines=[]
for k,v in macros.items():
    if abs(v)>=1e6: txt=f'{v:.3e}'
    else: txt=f'{v:.3f}'
    lines.append(f'\\newcommand{{\\{k}}}{{{txt}}}')
(T/'measured_macros.tex').write_text('\n'.join(lines)+'\n')
if PAPER_SOURCE is not None:
    (PAPER_SOURCE/'figures').mkdir(parents=True,exist_ok=True)
    (PAPER_SOURCE/'tables').mkdir(parents=True,exist_ok=True)
    for path in F.iterdir():
        if path.is_file(): shutil.copy2(path,PAPER_SOURCE/'figures'/path.name)
    for path in T.iterdir():
        if path.is_file(): shutil.copy2(path,PAPER_SOURCE/'tables'/path.name)
print('generated',len(list(F.glob('*'))),'figures and',len(list(T.glob('*'))),'table files')
if PAPER_SOURCE is not None:
    print('synchronized publication assets to',PAPER_SOURCE)
