#!/usr/bin/env python3
"""Generate all R9 tables, measured-value macros, and paper figures."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results'; SOURCE=ROOT.parent/'source'; TABLES=SOURCE/'tables'; FIGS=SOURCE/'figures'
TABLES.mkdir(exist_ok=True); FIGS.mkdir(exist_ok=True)

CITY_NAMES={'manhattan':'Manhattan','san_francisco':'San Francisco','washington_dc':'Washington, DC'}

def continuous_table():
    df=pd.read_csv(RESULTS/'revision_continuous_dual_city.csv')
    lines=[r'\begin{tabular}{@{}llrrrrr@{}}',r'\toprule',r'Domain & Red & $V/T$ & Exact LB & Exact UB & Gap/UB & Gain/const. \\',r'\midrule']
    for _,r in df.sort_values(['city','level']).iterrows():
        gapub=100*(r.exact_p1_upper-r.exact_rt0_lower)/r.exact_p1_upper
        lines.append(f"{CITY_NAMES[r.city]} & {int(r.level)} & {int(r.vertices)}/{int(r.triangles)} & {r.exact_rt0_lower:.3f} & {r.exact_p1_upper:.3f} & {gapub:.1f}\\% & {r.upper_improvement_vs_constant_pct:.1f}\\% \\\\")
    lines += [r'\bottomrule',r'\end{tabular}']
    (TABLES/'r9_continuous_dual_table.tex').write_text('\n'.join(lines)+'\n')

def gap_adaptive_table():
    ad=pd.read_csv(RESULTS/'r9_continuous_dual_adaptive.csv')
    red=pd.read_csv(RESULTS/'revision_continuous_dual_city.csv')
    lines=[r'\begin{tabular}{@{}lrrrrrr@{}}',r'\toprule',
           r'Domain & Base $T$ & Base width & Red $T$/width & Gap-adapt. $T$/width & $T$ saved & Width gain \\',r'\midrule']
    records=[]
    for city in ['manhattan','san_francisco','washington_dc']:
        base=red[(red.city==city)&(red.level==0)].iloc[0]
        uniform=red[(red.city==city)&(red.level==1)].iloc[0]
        adaptive=ad[(ad.city==city)&(ad.level==2)].iloc[0]
        base_width=base.exact_p1_upper-base.exact_rt0_lower
        uniform_width=uniform.exact_p1_upper-uniform.exact_rt0_lower
        adaptive_width=adaptive.absolute_unrestricted_gap
        saved=100*(1-adaptive.triangles/uniform.triangles)
        gain=100*(1-adaptive_width/uniform_width)
        records.append((city,saved,gain))
        lines.append(f"{CITY_NAMES[city]} & {int(base.triangles)} & {base_width:.3f} & {int(uniform.triangles)}/{uniform_width:.3f} & {int(adaptive.triangles)}/{adaptive_width:.3f} & {saved:.1f}\\% & {gain:.1f}\\% \\\\")
    lines += [r'\bottomrule',r'\end{tabular}']
    (TABLES/'r9_adaptive_bracket_table.tex').write_text('\n'.join(lines)+'\n')
    return records

def berlin_table():
    df=pd.read_csv(RESULTS/'r9_berlin_aipo_matched.csv')
    lines=[r'\begin{tabular}{@{}rrrrrrr@{}}',r'\toprule',r'Grid & $\varepsilon$ & Exact LB & CFEM & AIPO & Gain & CFEM gap \\',r'\midrule']
    for _,r in df.sort_values(['anchor_nx','epsilon']).iterrows():
        lines.append(f"{int(r.anchor_nx)}$\\times${int(r.anchor_ny)} & {r.epsilon:.1f} & {r.finite_node_exact_dual_lower:.3f} & {r.cfem_exact_node_upper:.3f} & {r.aipo_deployed_utility:.3f} & {r.cfem_reduction_vs_aipo_pct:.2f}\\% & {r.cfem_exact_gap_vs_node_lower_pct:.2f}\\% \\\\")
    lines += [r'\bottomrule',r'\end{tabular}']
    (TABLES/'r9_berlin_aipo_table.tex').write_text('\n'.join(lines)+'\n')

def berlin_prior_table():
    r=pd.read_csv(RESULTS/'r9_berlin_prior_transfer.csv').iloc[0]
    lines=[r'\begin{tabular}{@{}rrrrrr@{}}',r'\toprule',
           r'Coreset & $\rho$ & $U_\nu-L_\nu$ & $2C\rho$ & Certified bound & Node excess \\',r'\midrule']
    lines.append(f"{int(r.coreset_zones)} & {r.rho_coupling_upper:.4f} & {r.finite_prior_width:.4f} & {r.prior_transfer_term_2Crho:.4f} & {r.certified_population_excess_bound:.4f} & {r.observed_finite_node_excess:.4f} \\\\")
    lines += [r'\bottomrule',r'\end{tabular}']
    (TABLES/'r9_berlin_prior_transfer_table.tex').write_text('\n'.join(lines)+'\n')

def runtime_table():
    df=pd.read_csv(RESULTS/'r9_exact_runtime_scaling.csv')
    lines=[r'\begin{tabular}{@{}rrrrrrr@{}}',r'\toprule',r'$K$ & Load/audit (s) & Exact p50 & p99 & max & Sample p50 & Den. bits \\',r'\midrule']
    for _,r in df.sort_values('outputs').iterrows():
        lines.append(f"{int(r.outputs)} & {r.authenticated_load_audit_median_seconds:.2f} & {r.exact_probability_median_ms:.2f} & {r.exact_probability_p99_ms:.2f} & {r.exact_probability_max_ms:.2f} & {r.exact_sample_median_ms:.2f} & {int(r.max_sampler_denominator_bits)} \\\\")
    lines += [r'\bottomrule',r'\end{tabular}']
    (TABLES/'r9_exact_runtime_table.tex').write_text('\n'.join(lines)+'\n')

def adaptive_table():
    df=pd.read_csv(RESULTS/'r9_city_longest_edge_adaptive.csv')
    lines=[r'\begin{tabular}{@{}lrrrrrr@{}}',r'\toprule',r'Domain & $T_0/T_A/T_U$ & Base & Adapt. & Gain/base & Gain/unif. & $\theta_{\min}:0/A$ \\',r'\midrule']
    rows=[]
    for city,g in df.groupby('city'):
        b=g[g.mesh_strategy=='base'].iloc[0]
        a=g[(g.mesh_strategy=='adaptive-lec')&(g.level==2)].iloc[0]
        u=g[g.mesh_strategy=='uniform-lec'].iloc[0]
        gb=(b.utility_km-a.utility_km)/b.utility_km*100
        gu=(u.utility_km-a.utility_km)/u.utility_km*100
        rows.append((city,gb,gu))
        lines.append(f"{CITY_NAMES[city]} & {int(b.triangles)}/{int(a.triangles)}/{int(u.triangles)} & {b.utility_km:.3f} & {a.utility_km:.3f} & {gb:.2f}\\% & {gu:.2f}\\% & {b.minimum_angle_degrees:.2f}/{a.minimum_angle_degrees:.2f} \\\\")
    lines += [r'\bottomrule',r'\end{tabular}']
    (TABLES/'r9_adaptive_table.tex').write_text('\n'.join(lines)+'\n')
    return rows

def shape_table():
    df=pd.read_csv(RESULTS/'r9_shape_regular_convergence.csv').sort_values('level')
    lines=[r'\begin{tabular}{@{}rrrrrr@{}}',r'\toprule',r'Red level & $V/T$ & Exact-private loss & Gain/base & $\theta_{\min}$ & Max cond. \\',r'\midrule']
    for _,r in df.iterrows():
        lines.append(f"{int(r.level)} & {int(r.vertices)}/{int(r.triangles)} & {r.utility_km:.4f} & {r.utility_improvement_vs_base_pct:.2f}\\% & {r.minimum_angle_degrees:.3f}$^\\circ$ & {r.maximum_affine_condition:.2f} \\\\")
    lines += [r'\bottomrule',r'\end{tabular}']
    (TABLES/'r9_shape_regular_table.tex').write_text('\n'.join(lines)+'\n')

def end_to_end_table():
    df=pd.read_csv(RESULTS/'r9_end_to_end_certificate.csv').sort_values('output_grid_m')
    lines=[r'\begin{tabular}{@{}rrrrrrrr@{}}',r'\toprule',r'Grid & $K$ & Finite LB & Finite UB & Gap & $H\delta$ & $2C\rho$ & E2E width \\',r'\midrule']
    for _,r in df.iterrows():
        lines.append(f"{int(r.output_grid_m)}$\\times${int(r.output_grid_m)} & {int(r.outputs)} & {r.finite_alphabet_exact_lower:.4f} & {r.finite_alphabet_exact_upper:.4f} & {r.finite_alphabet_gap:.4f} & {r.output_cover_radius_delta:.3f} & {2*r.prior_transfer_each_side:.4f} & {r.end_to_end_excess_bound:.4f} \\\\")
    lines += [r'\bottomrule',r'\end{tabular}']
    (TABLES/'r9_end_to_end_table.tex').write_text('\n'.join(lines)+'\n')

def macros(utility_adaptive_rows, gap_records):
    b=pd.read_csv(RESULTS/'r9_berlin_aipo_matched.csv'); b=b[(b.anchor_nx==8)&(b.anchor_ny==8)]
    rt=pd.read_csv(RESULTS/'r9_exact_runtime_scaling.csv'); r128=rt[rt.outputs==128].iloc[0]
    conc_path = RESULTS/'r9_exact_runtime_concurrency.csv'
    if not conc_path.exists() or conc_path.stat().st_size <= 1:
        conc_path = RESULTS/'r9_exact_runtime_concurrency_128.csv'
    cc=pd.read_csv(conc_path); c4=cc[cc.workers==4].iloc[0]
    policy=json.loads((RESULTS/'r9_runtime_policy_tests.json').read_text())
    cd=pd.read_csv(RESULTS/'revision_continuous_dual_city.csv'); l1=cd[cd.level==1]
    sr=pd.read_csv(RESULTS/'r9_shape_regular_convergence.csv'); sr2=sr[sr.level==2].iloc[0]
    e2e=pd.read_csv(RESULTS/'r9_end_to_end_certificate.csv'); e4=e2e[e2e.output_grid_m==4].iloc[0]
    bp=pd.read_csv(RESULTS/'r9_berlin_prior_transfer.csv').iloc[0]
    gbase=np.mean([r[1] for r in utility_adaptive_rows]); gunif=np.mean([r[2] for r in utility_adaptive_rows])
    ad=pd.read_csv(RESULTS/'r9_continuous_dual_adaptive.csv')
    first=ad[ad.level==1]; second=ad[ad.level==2]
    saved=[r[1] for r in gap_records]; width_gain=[r[2] for r in gap_records]
    text='\n'.join([
      rf'\newcommand{{\RNineBerlinGainStrong}}{{{b.loc[b.epsilon==1.6,"cfem_reduction_vs_aipo_pct"].iloc[0]:.2f}\%}}',
      rf'\newcommand{{\RNineBerlinGainMid}}{{{b.loc[b.epsilon==0.8,"cfem_reduction_vs_aipo_pct"].iloc[0]:.2f}\%}}',
      rf'\newcommand{{\RNineBerlinGainStrongPrivacy}}{{{b.loc[b.epsilon==0.2,"cfem_reduction_vs_aipo_pct"].iloc[0]:.2f}\%}}',
      rf'\newcommand{{\RNineBerlinTightGap}}{{{b.loc[b.epsilon==0.2,"cfem_exact_gap_vs_node_lower_pct"].iloc[0]:.3f}\%}}',
      rf'\newcommand{{\RNineKMaxMedian}}{{{r128.exact_probability_median_ms:.2f}}}',
      rf'\newcommand{{\RNineKMaxPninetyNine}}{{{r128.exact_probability_p99_ms:.2f}}}',
      rf'\newcommand{{\RNineKMaxMaximum}}{{{r128.exact_probability_max_ms:.2f}}}',
      rf'\newcommand{{\RNineKMaxLoad}}{{{r128.authenticated_load_audit_median_seconds:.2f}}}',
      rf'\newcommand{{\RNineKMaxSampleMedian}}{{{r128.exact_sample_median_ms:.2f}}}',
      rf'\newcommand{{\RNineConcurrencyQPS}}{{{c4.aggregate_queries_per_second:.1f}}}',
      rf'\newcommand{{\RNineConcurrencySpeedup}}{{{c4.speedup_vs_one:.2f}}}',
      rf'\newcommand{{\RNinePolicyQueries}}{{{policy["shared_denominator_equivalence_queries"]}}}',
      rf'\newcommand{{\RNineContinuousGapRange}}{{{(100*(l1.exact_p1_upper-l1.exact_rt0_lower)/l1.exact_p1_upper).min():.1f}--{(100*(l1.exact_p1_upper-l1.exact_rt0_lower)/l1.exact_p1_upper).max():.1f}\%}}',
      rf'\newcommand{{\RNineAdaptiveTriangleSavingRange}}{{{min(saved):.1f}--{max(saved):.1f}\%}}',
      rf'\newcommand{{\RNineAdaptiveWidthGainRange}}{{{min(width_gain):.1f}--{max(width_gain):.1f}\%}}',
      rf'\newcommand{{\RNineAdaptiveFirstMarkedShareRange}}{{{first.top_marked_indicator_share_pct.min():.1f}--{first.top_marked_indicator_share_pct.max():.1f}\%}}',
      rf'\newcommand{{\RNineAdaptiveSecondMarkedShareRange}}{{{second.top_marked_indicator_share_pct.min():.1f}--{second.top_marked_indicator_share_pct.max():.1f}\%}}',
      rf'\newcommand{{\RNineAdaptiveGapReductionRange}}{{{second.cumulative_gap_reduction_pct.min():.1f}--{second.cumulative_gap_reduction_pct.max():.1f}\%}}',
      rf'\newcommand{{\RNineAdaptiveBaseMean}}{{{gbase:.2f}\%}}',
      rf'\newcommand{{\RNineAdaptiveUniformMean}}{{{gunif:.2f}\%}}',
      rf'\newcommand{{\RNineShapeGain}}{{{sr2.utility_improvement_vs_base_pct:.2f}\%}}',
      rf'\newcommand{{\RNineEndToEndWidth}}{{{e4.end_to_end_excess_bound:.4f}}}',
      rf'\newcommand{{\RNineFiniteGap}}{{{e4.finite_alphabet_gap:.4f}}}',
      rf'\newcommand{{\RNineBerlinPriorRho}}{{{bp.rho_coupling_upper:.6f}}}',
      rf'\newcommand{{\RNineBerlinPriorFiniteWidth}}{{{bp.finite_prior_width:.4f}}}',
      rf'\newcommand{{\RNineBerlinPriorTransfer}}{{{bp.prior_transfer_term_2Crho:.4f}}}',
      rf'\newcommand{{\RNineBerlinPriorBound}}{{{bp.certified_population_excess_bound:.4f}}}',
      rf'\newcommand{{\RNineBerlinPriorObserved}}{{{bp.observed_finite_node_excess:.4f}}}',
      rf'\newcommand{{\RNineBerlinPriorConstant}}{{{bp.transfer_constant_C:.3f}}}',
    ])+'\n'
    (TABLES/'r9_measured_macros.tex').write_text(text)


def runtime_class_table():
    df=pd.read_csv(RESULTS/'r9_exact_runtime_scaling.csv')
    r=df[df.outputs==128].iloc[0]
    rows=[
      ('Random interior',int(r.random_interior_queries),'random_interior'),
      ('Vertices',int(r.vertex_queries),'vertex'),
      ('Interior edges',int(r.interior_edge_midpoints),'interior_edge_midpoint'),
      ('Boundary edges',int(r.boundary_edge_midpoints),'boundary_edge_midpoint'),
      ('Near boundary',int(r.near_boundary_queries),'near_boundary_interior'),
    ]
    lines=[r'\begin{tabular}{@{}lrrrr@{}}',r'\toprule',r'Query class & $n$ & p50 & p99 & max \\',r'\midrule']
    for label,n,key in rows:
        lines.append(f"{label} & {n} & {r[f'exact_{key}_median_ms']:.2f} & {r[f'exact_{key}_p99_ms']:.2f} & {r[f'exact_{key}_max_ms']:.2f} \\\\")
    lines += [r'\bottomrule',r'\end{tabular}']
    (TABLES/'r9_runtime_classes_table.tex').write_text('\n'.join(lines)+'\n')


def solver_breadth_table():
    city=pd.read_csv(RESULTS/'r9_city_longest_edge_adaptive.csv')
    berlin=pd.read_csv(RESULTS/'r9_berlin_aipo_matched.csv')
    scale=pd.read_csv(RESULTS/'revision_city_joint_scaling.csv')
    rows=[]
    for c,label in [('san_francisco','SF adapt.'),('washington_dc','DC adapt.'),('manhattan','Manh. adapt.')]:
        r=city[(city.city==c)&(city.mesh_strategy=='adaptive-lec')&(city.level==2)].iloc[0]
        rows.append((label,int(r.outputs),f"{int(r.vertices)}/{int(r.triangles)}",int(r.variables),int(r.full_constraints),float(r.solve_seconds),float(r.audit_ratio)))
    r=berlin[(berlin.anchor_nx==8)&(berlin.epsilon==1.6)].iloc[0]
    rows.append(('Berlin 8x8',int(r.outputs),f"{int(r.anchors)}/{2*int(r.anchor_nx)*int(r.anchor_ny)}",int(r.cfem_variables),int(r.cfem_inequalities),float(r.cfem_solve_seconds),float(r.cfem_exact_quantized_audit_ratio)))
    r=scale[scale.outputs==128].iloc[0]
    rows.append(('Manh. $K=128$',int(r.outputs),f"{int(r.vertices)}/{int(r.triangles)}",int(r.variables),int(r.full_constraints),float(r.total_seconds if 'total_seconds' in r.index else r.solve_seconds),float(r.audit_ratio)))
    lines=[r'\begin{tabular}{@{}lrrrrrr@{}}',r'\toprule',r'Instance & $K$ & $V/T$ & Vars & Rows & Solve (s) & Audit \\',r'\midrule']
    for label,k,vt,var,rowsn,sec,audit in rows:
        lines.append(f"{label} & {k} & {vt} & {var} & {rowsn} & {sec:.2f} & {audit:.4f} \\\\")
    lines += [r'\bottomrule',r'\end{tabular}']
    (TABLES/'r9_solver_breadth_table.tex').write_text('\n'.join(lines)+'\n')

def main_figure():
    cd=pd.read_csv(RESULTS/'revision_continuous_dual_city.csv')
    ad=pd.read_csv(RESULTS/'r9_continuous_dual_adaptive.csv')
    b=pd.read_csv(RESULTS/'r9_berlin_aipo_matched.csv'); b=b[b.anchor_nx==8].sort_values('epsilon')
    rt=pd.read_csv(RESULTS/'r9_exact_runtime_scaling.csv').sort_values('outputs')
    fig,axs=plt.subplots(2,2,figsize=(7.0,4.15))
    labels=['Manh.','SF','DC']; cities=['manhattan','san_francisco','washington_dc']
    markers=['o','s','^']
    for city,label,marker in zip(cities,labels,markers):
        base=cd[(cd.city==city)&(cd.level==0)].iloc[0]
        uniform=cd[(cd.city==city)&(cd.level==1)].iloc[0]
        a1=ad[(ad.city==city)&(ad.level==1)].iloc[0]
        a2=ad[(ad.city==city)&(ad.level==2)].iloc[0]
        base_width=base.exact_p1_upper-base.exact_rt0_lower
        tx=np.asarray([1.0,a1.triangles/base.triangles,a2.triangles/base.triangles],dtype=float)
        wy=np.asarray([1.0,a1.absolute_unrestricted_gap/base_width,a2.absolute_unrestricted_gap/base_width],dtype=float)
        axs[0,0].plot(tx,wy,marker=marker,label=label)
        axs[0,0].scatter([uniform.triangles/base.triangles],
                         [(uniform.exact_p1_upper-uniform.exact_rt0_lower)/base_width],
                         marker='x')
    axs[0,0].set_xlabel('Triangles / base'); axs[0,0].set_ylabel('Width / base')
    axs[0,0].set_title('(a) Exact gap-driven refinement'); axs[0,0].legend(fontsize=6)
    axs[0,0].text(.98,.96,'x = uniform red',transform=axs[0,0].transAxes,
                  ha='right',va='top',fontsize=6)

    axs[0,1].plot(b.epsilon,b.cfem_exact_node_upper,marker='o',label='CFEM')
    axs[0,1].plot(b.epsilon,b.aipo_deployed_utility,marker='s',label='AIPO')
    axs[0,1].plot(b.epsilon,b.finite_node_exact_dual_lower,marker='^',label='node LB')
    axs[0,1].set_xlabel('$\\varepsilon$'); axs[0,1].set_ylabel('Expected loss')
    axs[0,1].set_title('(b) Matched Berlin'); axs[0,1].legend(fontsize=6)

    x=np.arange(3); w=.34
    first=[ad[(ad.city==c)&(ad.level==1)].top_marked_indicator_share_pct.iloc[0] for c in cities]
    second=[ad[(ad.city==c)&(ad.level==2)].top_marked_indicator_share_pct.iloc[0] for c in cities]
    axs[1,0].bar(x-w/2,first,w,label='round 1')
    axs[1,0].bar(x+w/2,second,w,label='round 2')
    axs[1,0].set_xticks(x,labels); axs[1,0].set_ylim(0,100)
    axs[1,0].set_ylabel('Gap in marked top third (%)')
    axs[1,0].set_title('(c) Exact local-gap concentration'); axs[1,0].legend(fontsize=6)

    axs[1,1].plot(rt.outputs,rt.exact_probability_median_ms,marker='o',label='p50')
    axs[1,1].plot(rt.outputs,rt.exact_probability_p99_ms,marker='s',label='p99')
    axs[1,1].set_xlabel('Outputs $K$'); axs[1,1].set_ylabel('Latency (ms)')
    axs[1,1].set_title('(d) Exact runtime'); axs[1,1].legend(fontsize=6)
    for ax in axs.ravel():
        ax.grid(True,axis='y',alpha=.25); ax.tick_params(labelsize=7)
    fig.tight_layout(pad=.7,w_pad=.8,h_pad=.8)
    fig.savefig(FIGS/'r9_new_evaluation.pdf',bbox_inches='tight')
    fig.savefig(FIGS/'r9_new_evaluation.png',dpi=220,bbox_inches='tight')
    plt.close(fig)


def certificate_figure():
    sr=pd.read_csv(RESULTS/'r9_shape_regular_convergence.csv').sort_values('level')
    e=pd.read_csv(RESULTS/'r9_end_to_end_certificate.csv').sort_values('output_grid_m')
    fig,axs=plt.subplots(1,2,figsize=(7.0,2.15))
    axs[0].plot(sr.triangles,sr.utility_km,marker='o')
    for _,r in sr.iterrows(): axs[0].annotate(f"L{int(r.level)}",(r.triangles,r.utility_km),xytext=(3,3),textcoords='offset points',fontsize=7)
    axs[0].set_xlabel('Triangles'); axs[0].set_ylabel('Task loss (km)'); axs[0].set_title('(a) Shape-regular red family')
    x=np.arange(len(e)); gap=e.finite_alphabet_gap.to_numpy(); prior=(2*e.prior_transfer_each_side).to_numpy(); alphabet=e.output_cover_radius_delta.to_numpy()
    axs[1].bar(x,gap,label='finite gap'); axs[1].bar(x,prior,bottom=gap,label='prior $2C\\rho$'); axs[1].bar(x,alphabet,bottom=gap+prior,label='alphabet $H\\delta$')
    axs[1].set_xticks(x,[f"{int(m)}x{int(m)}" for m in e.output_grid_m]); axs[1].set_ylabel('Certified excess'); axs[1].set_title('(b) End-to-end decomposition'); axs[1].legend(fontsize=6)
    for ax in axs: ax.grid(True,axis='y',alpha=.25); ax.tick_params(labelsize=7)
    fig.tight_layout(pad=.7,w_pad=1.0)
    fig.savefig(FIGS/'r9_certificate_refinement.pdf',bbox_inches='tight')
    fig.savefig(FIGS/'r9_certificate_refinement.png',dpi=220,bbox_inches='tight')
    plt.close(fig)

def main():
    continuous_table(); berlin_table(); berlin_prior_table(); runtime_table(); runtime_class_table(); solver_breadth_table(); rows=adaptive_table(); gap_records=gap_adaptive_table(); shape_table(); end_to_end_table(); macros(rows, gap_records); main_figure(); certificate_figure()
    print('generated R9 tables, macros, and figures')
if __name__=='__main__': main()
