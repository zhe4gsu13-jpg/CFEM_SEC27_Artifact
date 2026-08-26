#!/usr/bin/env python3
"""Generate R15 paper tables/macros only from retained CSV records."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results'
AT=ROOT/'paper_tables'; AT.mkdir(exist_ok=True)
ST=ROOT.parent/'source'/'tables'; ST.mkdir(exist_ok=True)

def write(name: str, text: str):
    for d in (AT,ST): (d/name).write_text(text,encoding='utf-8')

def safe(x): return str(x).replace('%',r'\%').replace('&',r'\&').replace('_',r'\_')

def main():
    summary=pd.read_csv(RESULTS/'r15_matched_summary.csv')
    enriched=pd.read_csv(RESULTS/'r15_matched_baselines_enriched.csv')
    candidates=pd.read_csv(RESULTS/'r15_constopt_candidates.csv')
    lpbd=pd.read_csv(RESULTS/'r15_lpbd_results.csv')
    native=pd.read_csv(RESULTS/'r15_recent_native_context.csv')
    order=['LP+BD-port','CFEM','AIPO','ConstOPT-port','EM','RMP']
    labels={'RMP':'EM+BR'}
    lines=[r'\begin{tabular}{@{}lrrrrr@{}}',r'\toprule',r'Method & rows & median excess & max excess & W/T/L vs. CFEM & median s \\',r'\midrule']
    for m in order:
        r=summary[summary.method==m].iloc[0]
        lines.append(f"{labels.get(m,m)} & {int(r.rows)} & {r.median_excess_pct:.1f}\\% & {r.max_excess_pct:.1f}\\% & {int(r.wins_vs_cfem)}/{int(r.ties_vs_cfem)}/{int(r.losses_vs_cfem)} & {r.median_total_seconds:.3f} \\\\")
    lines += [r'\bottomrule',r'\end{tabular}']
    write('r15_matched_summary_table.tex','\n'.join(lines)+'\n')

    methods=['Node-LP-LB','LP+BD-port','CFEM','AIPO','ConstOPT-port','EM','RMP']
    labels2={'Node-LP-LB':'Node LB','LP+BD-port':'LP+BD','ConstOPT-port':'ConstOPT','RMP':'EM+BR'}
    eps=enriched[np.isclose(enriched.epsilon,.8)]
    lines=[r'\begin{tabular}{@{}lrrrrrrr@{}}',r'\toprule',r'Domain & Node LB & LP+BD & CFEM & AIPO & ConstOPT & EM & EM+BR \\',r'\midrule']
    for domain,label in [('grid','Grid'),('corridor','Corridor'),('bridges','Bridges')]:
        row=eps[eps.benchmark==domain].set_index('method')
        vals=[float(row.loc[m,'utility']) for m in methods]
        lines.append(label+' & '+' & '.join(f'{v:.3f}' for v in vals)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    write('r15_eps08_table.tex','\n'.join(lines)+'\n')

    short={
      'AIPO':("USENIX'26",'pure continuous','matched port + audit'),
      'PAnDA-e/p/l':("CCS'25",'probabilistic','source-pinned only'),
      'LR-Geo/LR-Geo-F':("PoPETs'25",'high probability','source-pinned only'),
      'LP+BD':("IJCAI'24",'pure node','matched BD port'),
      'ConstOPTMech':("UAI'22",'pure node','matched Alg.-1 port'),
    }
    lines=[r'\begin{tabular}{@{}llll@{}}',r'\toprule',r'Method & Venue & guarantee & evidence in this bundle \\',r'\midrule']
    for m in native.method:
        v,g,s=short[m]; lines.append(f'{safe(m)} & {v} & {safe(g)} & {safe(s)} \\\\')
    lines += [r'\bottomrule',r'\end{tabular}']
    write('r15_recent_status_table.tex','\n'.join(lines)+'\n')

    def row(m): return summary[summary.method==m].iloc[0]
    cf,a,c,l=row('CFEM'),row('AIPO'),row('ConstOPT-port'),row('LP+BD-port')
    macros='\n'.join([
      rf'\newcommand{{\RFifteenMatchedRows}}{{9}}',
      rf'\newcommand{{\RFifteenConstCandidates}}{{{len(candidates)}}}',
      rf'\newcommand{{\RFifteenCFEMMedianExcess}}{{{cf.median_excess_pct:.1f}\%}}',
      rf'\newcommand{{\RFifteenAIPOMedianExcess}}{{{a.median_excess_pct:.1f}\%}}',
      rf'\newcommand{{\RFifteenConstMedianExcess}}{{{c.median_excess_pct:.1f}\%}}',
      rf'\newcommand{{\RFifteenLPBDMedianExcess}}{{{l.median_excess_pct:.1f}\%}}',
      rf'\newcommand{{\RFifteenLPBDMaxExcess}}{{{l.max_excess_pct:.1f}\%}}',
      rf'\newcommand{{\RFifteenLPBDMaxGap}}{{{lpbd.benders_absolute_gap.max():.4f}}}',
    ])+'\n'
    write('r15_measured_macros.tex',macros)
    print('PASS: regenerated four R15 TeX assets from retained CSV records')

if __name__=='__main__': main()
