import pandas as pd, numpy as np, json
from pathlib import Path
R=Path(r'D:\dsh\downloads\STILL_V6\results')
S=pd.read_csv(R/'still_v6_summary.csv')
METH=['STILL_Zero','STILL_Full','ipSAE','Random']
def fmt(x):
    if pd.isna(x): return 'NA'
    return f'{x:.4f}'
def tab(mode,cs,ep,subset='full',methods=METH,k=10):
    d=S[(S['mode']==mode)&(S['cohort_set']==cs)&(S['endpoint']==ep)&(S['subset']==subset)&(S['k']==k)]
    lines=['| Method | AUPRC | AUROC | Hits@10 | macro P@10 | macro EF@10 | HitRateMax | EFMax |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for m in methods:
        r=d[d['method']==m]
        if len(r)==0: lines.append(f'| {m} | NA | NA | NA | NA | NA | NA | NA |'); continue
        r=r.iloc[0]
        lines.append('| '+m+' | '+' | '.join(fmt(r[c]) for c in ['AUPRC','AUROC','Hits_at_k','macro_P_at_k','macro_EF_at_k','HitRateMax','EFMax'])+' |')
    return '\n'.join(lines)
out=[]
for mode in ['static','4a']:
    for cs,ep in [('ALL5','label_binary'),('nonCao','label_binary'),('PB+AN','label_binary'),('Cao','label_binary'),('AN','label_binary'),('PB','label_binary'),('CAO','label_binary'),('WATSON','label_binary'),('BENNETT','label_binary'),('Cao','high100'),('Cao','cao_sc50_10nM'),('AN','an_10nM')]:
        out.append(f'### {mode} {cs} {ep}\n\n'+tab(mode,cs,ep)+'\n')
for ep in ['abg_binary','abg_high100','abg_10nM']:
    out.append(f'### static ABG {ep}\n\n'+tab('static','ABG',ep)+'\n')
for cs,ep in [('std1043_ALL5','label_binary'),('std1043_nonCao','label_binary'),('std1043_PB+AN','label_binary'),('std1043_Cao','label_binary'),('std1043_Cao','high100'),('std1043_AN','an_10nM')]:
    out.append(f'### static {cs} {ep}\n\n'+tab('static',cs,ep,subset='std1043')+'\n')
# WTL
W=pd.read_csv(R/'still_v6_wtl_wilcoxon.csv')
out.append('## WTL\n\n| mode | set | endpoint | metric | comparison | n | W | T | L | mean_diff | p |\n|---|---|---|---|---|---:|---:|---:|---:|---:|---:|\n')
for _,r in W.iterrows():
    out.append(f"| {r['mode']} | {r['cohort_set']} | {r['endpoint']} | {r['metric']} | {r['comparison']} | {int(r['n_targets'])} | {int(r['wins'])} | {int(r['ties'])} | {int(r['losses'])} | {r['mean_diff']:.4g} | {r['p_value']:.4g} |\n")
# ablation
abl=S[(S['k']==10)&(S['subset']=='full')]
for mode in ['static','4a']:
    out.append(f'\n## Ablation ALL5 {mode}\n\n| method | AUPRC | AUROC | Hits@10 | EF@10 | HitRateMax | EFMax |\n|---|---:|---:|---:|---:|---:|---:|\n')
    for m in ['P1','P2','P3','P4','P5a','P5b','Z_phys_Zero','Z_phys_Full','ipSAE','STILL_Zero','STILL_Full']:
        r=abl[(abl['mode']==mode)&(abl['cohort_set']=='ALL5')&(abl['endpoint']=='label_binary')&(abl['method']==m)]
        if len(r): r=r.iloc[0]; out.append(f"| {m} | {r['AUPRC']:.4f} | {r['AUROC']:.4f} | {r['Hits_at_k']:.2f} | {r['macro_EF_at_k']:.4f} | {r['HitRateMax']:.4f} | {r['EFMax']:.4f} |\n")
# pillar corr
C=pd.read_csv(R/'still_v6_pillar_correlation.csv')
for mode in ['static','4a']:
    d=C[(C['mode']==mode)&(C['scope']=='pooled')].pivot(index='pillar_a',columns='pillar_b',values='rho').reindex(index=['P1','P2','P3','P4','P5a','P5b'],columns=['P1','P2','P3','P4','P5a','P5b'])
    out.append(f'\n## Pillar correlation {mode}\n\n| | '+' | '.join(d.columns)+' |\n|---|'+'---:|'*len(d.columns)+'\n')
    for idx,row in d.iterrows():
        out.append('| '+idx+' | '+' | '.join(f'{v:.3f}' for v in row.values)+' |\n')
# 4A robustness
RS=pd.read_csv(R/'still_v6_4a_robustness_summary.csv')
out.append('\n## 4A robustness\n\n| method | mean Spearman | median Spearman | mean top10 overlap % | n targets |\n|---|---:|---:|---:|---:|\n')
for _,r in RS.iterrows(): out.append(f"| {r['method']} | {r['mean_spearman']:.4f} | {r['median_spearman']:.4f} | {r['mean_top10_overlap_pct']:.2f} | {int(r['n_targets'])} |\n")
# phase diag
D=pd.read_csv(R/'still_v6_diagnostics_phase.csv')
out.append('\n## Phase diagnostics by mode/cohort\n\n| mode | cohort | n_construct_targets | median N | median rho_sat | median beta_lock | median Lambda | median D_epi | median alpha_epi |\n|---|---|---:|---:|---:|---:|---:|---:|---:|\n')
for (mo,co),g in D.groupby(['mode','cohort']):
    out.append(f"| {mo} | {co} | {len(g)} | {g['N_pool'].median():.1f} | {g['rho_sat'].median():.4f} | {g['beta_lock'].median():.4f} | {g['Lambda_phys'].median():.4f} | {g['D_epi'].median():.4f} | {g['alpha_epi'].median():.4f} |\n")
text=''.join(out)
open(R.parent/'report_tables.md','w',encoding='utf-8').write(text)
print('wrote report_tables.md',len(text))
