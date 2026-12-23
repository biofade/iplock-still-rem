import pandas as pd, numpy as np, json, os
from pathlib import Path
BASE=Path(r'D:\dsh\downloads\STILL_V6'); R=BASE/'results'; D=BASE/'data'
M=pd.read_csv(D/'still_v6_manifest.csv')
# input inventory
rows=[]
for (mode,cohort),sub in M.groupby(['mode','cohort']):
    n_pae=sum(os.path.exists(str(p)) for p in sub['pae'])
    n_cif=sum(os.path.exists(str(p)) for p in sub['cif'])
    n_plddt=sum(os.path.exists(str(p)) for p in sub['plddt_path'] if pd.notna(p))
    rows.append(dict(mode=mode,cohort=cohort,n_rows=len(sub),n_cif=n_cif,n_pae=n_pae,n_plddt=n_plddt,
                     n_pos=int((pd.to_numeric(sub['label'],errors='coerce')==1).sum()),
                     n_high100=int((pd.to_numeric(sub['label_high100'],errors='coerce')==1).sum()),
                     n_10nM=int((pd.to_numeric(sub['label_10nM'],errors='coerce')==1).sum()),
                     n_std1043=int(sub['in_std1043'].sum()) if 'in_std1043' in sub else 0,
                     n_targets=int(sub[['cohort','target']].drop_duplicates().shape[0]),
                     n_construct_groups=int(sub['group_id'].nunique())))
inv=pd.DataFrame(rows); inv.to_csv(R/'still_v6_input_inventory.csv',index=False)
F=pd.read_csv(R/'still_v6_all_features.csv')
model_cols=['x1','x2','x3','x4','x5a','x5b','u_elec','u_kon','u_koff','S_k','S_STILL_zero','S_STILL_full','Z_phys_zero','Z_phys_full','clash','sum_c','median_pae','nB','nT','target_mu_cov','D_epi','alpha_epi','beta_lock','Lambda_phys','rho_sat','phi_sat','Delta_S','Q25_S','Q90_S']
model_cols=[c for c in model_cols if c in F.columns]
nan_counts={c:int(F[c].isna().sum()) for c in model_cols}
q=dict(n_rows=int(len(F)), nan_counts=nan_counts, total_nan_model=int(sum(nan_counts.values())),
       esm_min_cov=float(F['target_mu_cov'].min()), esm_ok_rate=float(F['esm_ok'].astype(str).str.lower().isin(['true','1']).mean()),
       pae_modes=F['pae_mode'].value_counts().to_dict(),
       finite_all=bool(np.isfinite(F[model_cols].to_numpy(float)).all()))
with open(R/'still_v6_feature_qa.json','w') as fh: json.dump(q,fh,indent=2)
# ESM coverage by mode/cohort
esm=F.groupby(['mode','cohort'],as_index=False).agg(n=('uid','size'),min_target_mu_cov=('target_mu_cov','min'),
    n_esm_ok=('esm_ok',lambda s: int(s.astype(str).str.lower().isin(['true','1']).sum())),
    n_targets=('target','nunique'))
esm.to_csv(R/'still_v6_esm_coverage.csv',index=False)
print(inv.to_string(index=False)); print(json.dumps(q,indent=2))
