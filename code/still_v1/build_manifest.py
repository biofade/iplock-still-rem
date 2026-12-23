import pandas as pd, numpy as np, hashlib, os
from pathlib import Path
OUT=Path(r'D:\dsh\downloads\STILL_V6\data'); OUT.mkdir(parents=True, exist_ok=True)
FINAL=Path(r'D:\dsh\downloads\GAUGE_v2.0_FINAL_ReproPack\data')
m=pd.read_csv(FINAL/'cohort_manifest.csv')
print('dev',m.shape)
m['design_id']=m['design_id'].astype(str); m['cohort']=m['cohort'].astype(str); m['target']=m['target'].astype(str)
m['tseq_hash']=m['target_seq'].fillna('').map(lambda s: hashlib.md5(str(s).encode()).hexdigest()[:16])
m['group_id']=m['cohort']+'|'+m['target']+'|'+m['tseq_hash']
# affinity
k=pd.read_csv(FINAL/'affinity_kd.csv')
k['design_id']=k['design_id'].astype(str)
print('aff rows',len(k),'unique',k.design_id.nunique(), 'kd nonnull', k.kd_nM.notna().sum())
m=m.merge(k[['design_id','kd_nM','kd_source']].drop_duplicates('design_id'),on='design_id',how='left')
print('matched kd', m.kd_nM.notna().sum())
# standard 1043 flag
s=pd.read_csv(FINAL/'stage1_selected_standard_1043.csv')
s['design_id']=s['design_id'].astype(str); s['cohort']=s['cohort'].astype(str)
std=set(zip(s.cohort,s.design_id))
m['in_std1043']=[ (c,d) in std for c,d in zip(m.cohort,m.design_id)]
print('std flag', m.in_std1043.sum())
# CAO sc50
cao=pd.read_csv(r'D:\dsh\downloads\Cao2022_release\tables\Cao2022_Overath_Cao_labels.csv')
cao['design_id']=cao['binder_id'].astype(str)
m=m.merge(cao[['design_id','sc50_ci_lb_nM','sc50_ci_ub_nM']].drop_duplicates('design_id'),on='design_id',how='left')
m['mode']='static'
m['dataset_key']=m['dataset_key'].fillna(m['cohort'])
m['plddt_path']=None
m['job_id']=m['design_id']
m['label_status']=np.where(m['label']>0.5,'positive','negative')
m['label_10nM']=np.where(m['label']>0.5,1.0,0.0)
m['label_high100']=pd.to_numeric(m['label_high100'],errors='coerce')
m['eval_ok']=True
cols=['cohort','design_id','job_id','target','dataset_key','mode','label','label_binder','label_high100','label_10nM','label_status','source_group','binder_seq','target_seq','tseq_hash','group_id','cif','pae','pae_format','plddt_path','kd_nM','kd_source','sc50_ci_lb_nM','sc50_ci_ub_nM','in_std1043','eval_ok']
dev=m[cols].copy()
dev['uid']='dev|'+dev['cohort']+'|'+dev['design_id']+'|static'
print('dev cols built',dev.shape)
# 4A rows
dev4=dev.copy(); dev4['mode']='4a'; dev4['uid']='dev|'+dev4['cohort']+'|'+dev4['design_id']+'|4a'
# AbGround
PAE=Path(r'D:\dsh\downloads\GAUGE_v2_Boltz2_PAE_2026-12-16')
man=pd.read_csv(PAE/'GAUGE_PAE_manifest.csv')
lab=pd.read_csv(PAE/'labels_master.csv')
ab=man[man.pool=='abground_vhh'].merge(lab[['job_id','label_status','binder','KD_nM','log10_KD_nM']],on='job_id',how='left')
print('abg rows',len(ab), ab.label_status.value_counts(dropna=False).to_dict())
ab=ab.rename(columns={'binder_sequence':'binder_seq','target_sequence':'target_seq','cif_path':'cif','pae_path':'pae','plddt_path':'plddt_path','KD_nM':'kd_nM','target':'target','design_id':'design_id'})
ab['cohort']='ABG'; ab['dataset_key']='ABG'; ab['mode']='static'
ab['design_id']=ab['design_id'].astype(str); ab['job_id']=ab['job_id'].astype(str)
ab['tseq_hash']=ab['target_seq'].astype(str).map(lambda s: hashlib.md5(s.encode()).hexdigest()[:16])
ab['group_id']='ABG|'+ab['target'].astype(str)+'|'+ab['tseq_hash']
ab['label']=np.where(ab['label_status']=='positive',1.0,np.where(ab['label_status']=='negative',0.0,np.nan))
ab['label_binder']=ab['label']
ab['label_high100']=np.where(ab['label']==1.0, (ab['kd_nM']<100).astype(float), np.where(ab['label']==0.0,0.0,np.nan))
ab['label_10nM']=np.where(ab['label']==1.0, (ab['kd_nM']<10).astype(float), np.where(ab['label']==0.0,0.0,np.nan))
ab['source_group']='abground_vhh'
ab['pae_format']='npz'
ab['in_std1043']=False
ab['eval_ok']=ab['label'].notna()
ab['log10_kd']=ab.get('log10_KD_nM')
ab['uid']='abg|'+ab['job_id']+'|static'
ab['label_status']=ab['label_status']
ab['kd_source']='AbGround'
ab['sc50_ci_lb_nM']=np.nan; ab['sc50_ci_ub_nM']=np.nan
abx=ab[cols+['uid']].copy()
master=pd.concat([dev,dev4,abx],ignore_index=True)
master['uid']=master['uid'].astype(str)
# fill missing labels for eval flags
master['eval_ok']=master['eval_ok'].astype(bool)
master.to_csv(OUT/'still_v6_manifest.csv',index=False)
print('master',master.shape)
print(master.groupby(['mode','cohort']).agg(n=('uid','size'),pos=('label','sum'),high=('label_high100','sum'),std=('in_std1043','sum')).to_string())
print('groups',master.groupby(['mode','group_id']).ngroups)
print(master[mode] if False else '')
