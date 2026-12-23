import pandas as pd, numpy as np
from scipy.stats import spearmanr
from pathlib import Path
R=Path(r'D:\dsh\downloads\STILL_V6\results')
F=pd.read_csv(R/'still_v6_all_features.csv')
SCORE={'STILL_Zero':'S_STILL_zero','STILL_Full':'S_STILL_full','ipSAE':'S_k','P1':'x1','P2':'x2','P3':'x3','P4':'x4','P5a':'x5a','P5b':'x5b','Z_phys_Zero':'Z_phys_zero','Z_phys_Full':'Z_phys_full'}
rows=[]
def add(mode,cohort,scores,kd):
    for m,col in SCORE.items():
        a=np.asarray(scores[col],float); b=np.asarray(kd,float)
        ok=np.isfinite(a)&np.isfinite(b)
        if ok.sum()>=3 and np.std(a[ok])>0 and np.std(b[ok])>0:
            rho,p=spearmanr(a[ok],b[ok])
        else: rho,p=np.nan,np.nan
        rows.append(dict(mode=mode,cohort=cohort,method=m,n=int(ok.sum()),spearman_with_log10KD=float(rho),p_value=float(p)))
for mode in ['static','4a']:
    for coh in ['AN','PB']:
        s=F[(F['mode']==mode)&(F['cohort']==coh)]
        kd=pd.to_numeric(s['kd_nM'],errors='coerce').to_numpy(float)
        add(mode,coh,s,np.where(kd>0,-np.log10(kd),np.nan))
s=F[(F['mode']=='static')&(F['cohort']=='ABG')]
kd=pd.to_numeric(s['kd_nM'],errors='coerce').to_numpy(float)
add('static','ABG',s,np.where(kd>0,-np.log10(kd),np.nan))
s=F[(F['mode']=='static')&(F['cohort']=='CAO')]
ub=pd.to_numeric(s['sc50_ci_ub_nM'],errors='coerce').to_numpy(float)
add('static','CAO',s,np.where(np.isfinite(ub)&(ub>0),-np.log10(ub),np.nan))
s=F[(F['mode']=='4a')&(F['cohort']=='CAO')]
ub=pd.to_numeric(s['sc50_ci_ub_nM'],errors='coerce').to_numpy(float)
add('4a','CAO',s,np.where(np.isfinite(ub)&(ub>0),-np.log10(ub),np.nan))
d=pd.DataFrame(rows); d.to_csv(R/'still_v6_affinity_spearman.csv',index=False)
print(d.groupby(['mode','cohort']).agg(n=('n','max')).to_string())
print(d[d.method.isin(['STILL_Zero','STILL_Full','ipSAE','Z_phys_Full'])].groupby(['mode','cohort']).head(4).to_string(index=False))
