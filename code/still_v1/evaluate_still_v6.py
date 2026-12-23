import os, json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(r'D:\dsh\downloads\STILL_V6'); RESULTS=BASE/'results'; DATA=BASE/'data'
F=pd.read_csv(RESULTS/'still_v6_all_features.csv')
for c in ['in_std1043','esm_ok','mapping_ok','eval_ok']:
    if c in F: F[c]=F[c].astype(str).str.lower().isin(['true','1','1.0'])
for c in ['label','label_high100','label_10nM']:
    if c in F: F[c]=pd.to_numeric(F[c],errors='coerce')
if 'eval_ok' not in F: F['eval_ok']=True
# Affinity-threshold sensitivity endpoints (the provided labels are not all <10 nM):
# AN = binder_final (KD available for positives), CAO = binder_400_nM (SC50 upper CI available).
F['label_an_10nM']=np.where(F['cohort']=='AN', np.where(pd.to_numeric(F.get('kd_nM'),errors='coerce')<10,1.0,0.0), np.nan)
F['label_cao_sc50_10nM']=np.where(F['cohort']=='CAO', np.where(pd.to_numeric(F.get('sc50_ci_ub_nM'),errors='coerce')<=10,1.0,0.0), np.nan)

METHODS=['STILL_Zero','STILL_Full','ipSAE','P1','P2','P3','P4','P5a','P5b','Z_phys_Zero','Z_phys_Full','Random']
SCORE_COLS={'STILL_Zero':'S_STILL_zero','STILL_Full':'S_STILL_full','ipSAE':'S_k','P1':'x1','P2':'x2','P3':'x3','P4':'x4','P5a':'x5a','P5b':'x5b','Z_phys_Zero':'Z_phys_zero','Z_phys_Full':'Z_phys_full'}
DEV=['AN','PB','CAO','WATSON','BENNETT']
SETS={'ALL5':DEV,'nonCao':['AN','PB','WATSON','BENNETT'],'PB+AN':['PB','AN'],'Cao':['CAO'],'AN':['AN'],'PB':['PB'],'CAO':['CAO'],'WATSON':['WATSON'],'BENNETT':['BENNETT']}
KS=[1,2,3,5,10,15]

def target_metrics(y,s):
    y=np.asarray(y,float); s=np.asarray(s,float)
    ok=np.isfinite(y)&np.isfinite(s); y=y[ok]; s=s[ok]
    n=len(y); npos=float(y.sum())
    out=dict(n=n,npos=npos)
    if 0<npos<n:
        out['AUPRC']=float(average_precision_score(y,s)); out['AUROC']=float(roc_auc_score(y,s))
    else:
        out['AUPRC']=np.nan; out['AUROC']=np.nan
    if n==0:
        return out, np.full(15,np.nan), (np.full(15,np.nan),np.full(15,np.nan))
    order=np.lexsort((np.arange(n),-s)); ys=y[order]
    hits=np.array([float(ys[:min(k,n)].sum()) for k in range(1,16)])
    ps=hits/np.array([max(1,min(k,n)) for k in range(1,16)],float)
    efs=ps/(npos/n) if npos>0 else np.full(15,np.nan)
    K_eff=int(min(15,max(1,npos))) if npos>0 else 1
    head=float(ys[:min(K_eff,n)].sum()) if npos>0 else np.nan
    hitmax=head/min(K_eff,npos) if npos>0 else np.nan
    efmax=(head/min(K_eff,n))/(npos/n) if npos>0 and n>0 else np.nan
    au=float(np.trapezoid(hits,x=np.arange(1,16))) if npos>0 else np.nan
    out.update(dict(K_eff=K_eff,head_hits_Keff=head,HitRateMax=hitmax,EFMax=efmax,
                    Hits_10=hits[9],Hits_15=hits[14],AU_Hits_1_15=au))
    return out, hits, (ps,efs)

def per_target_tables(f, label_col):
    rows=[]; top_rows=[]
    for (cohort,target),g in f.groupby(['cohort','target'],sort=False):
        cohort=str(cohort); target=str(target); gid=f'{cohort}|{target}'
        cg=int(g['group_id'].nunique())
        y=g[label_col].to_numpy(float); n=len(y); npos=float(np.nansum(y))
        for method in METHODS:
            if method=='Random':
                if npos>0:
                    p=npos/n
                    hits=np.array([min(k,n)*p for k in range(1,16)])
                    ps=np.full(15,p); efs=np.full(15,1.0)
                    au=float(np.trapezoid(hits,x=np.arange(1,16)))
                    Keff=int(min(15,max(1,npos))); head=min(Keff,n)*p
                    m=dict(n=n,npos=npos,K_eff=Keff,head_hits_Keff=head,HitRateMax=p,EFMax=1.0,
                           Hits_10=hits[9],Hits_15=hits[14],AU_Hits_1_15=au,
                           AUPRC=float(p) if 0<npos<n else np.nan,AUROC=0.5 if 0<npos<n else np.nan)
                else:
                    m=dict(n=n,npos=0,K_eff=1,head_hits_Keff=np.nan,HitRateMax=np.nan,EFMax=np.nan,
                           Hits_10=np.nan,Hits_15=np.nan,AU_Hits_1_15=np.nan,AUPRC=np.nan,AUROC=np.nan)
                    hits=np.full(15,np.nan); ps=np.full(15,np.nan); efs=np.full(15,np.nan)
            else:
                s=g[SCORE_COLS[method]].to_numpy(float)
                m,hits,(ps,efs)=target_metrics(y,s)
            m.update(cohort=cohort,group_id=gid,target=target,construct_groups=cg,method=method)
            rows.append(m)
            for k in range(1,16):
                top_rows.append(dict(cohort=cohort,group_id=gid,target=target,construct_groups=cg,method=method,
                                      n=n,npos=npos,k=k,hits=hits[k-1],P_at_k=ps[k-1],EF_at_k=efs[k-1]))
    return pd.DataFrame(rows), pd.DataFrame(top_rows)

def build_cache(F):
    cache={}
    for mode in ['static','4a']:
        for cohort in DEV:
            for subset in ['full','std1043']:
                base=F[(F['mode']==mode)&(F['cohort']==cohort)&(F['eval_ok']==True)]
                if subset=='std1043': base=base[base['in_std1043']==True]
                eps=[('label_binary','label')]
                if cohort=='AN': eps.append(('an_10nM','label_an_10nM'))
                if cohort=='CAO': eps.extend([('high100','label_high100'),('cao_sc50_10nM','label_cao_sc50_10nM')])
                for ep,lc in eps:
                    ff=base[base[lc].notna()]
                    if len(ff)==0: continue
                    cache[(mode,cohort,ep,subset)]=per_target_tables(ff,lc)
    base=F[(F['mode']=='static')&(F['cohort']=='ABG')&(F['eval_ok']==True)]
    for ep,lc in [('abg_binary','label'),('abg_high100','label_high100'),('abg_10nM','label_10nM')]:
        ff=base[base[lc].notna()]
        if len(ff)==0: continue
        cache[('static','ABG',ep,'full')]=per_target_tables(ff,lc)
    return cache

def aggregate_block(per, top):
    mixed=per[(per.npos>0)&(per.npos<per.n)]
    posb=per[per.npos>0]
    out=[]
    for method in METHODS:
        mm=mixed[mixed.method==method]; pp=posb[posb.method==method]
        tm=top[(top.method==method)&(top.k.isin(KS))]
        for k in KS:
            tpos=tm[(tm.k==k)&(tm.npos>0)]
            out.append(dict(method=method,k=k,
                AUPRC=float(mm['AUPRC'].mean()) if len(mm) else np.nan,
                AUROC=float(mm['AUROC'].mean()) if len(mm) else np.nan,
                Hits_at_k=float(tpos['hits'].sum()) if len(tpos) else np.nan,
                macro_P_at_k=float(tpos['P_at_k'].mean()) if len(tpos) else np.nan,
                macro_EF_at_k=float(tpos['EF_at_k'].mean()) if len(tpos) else np.nan,
                AU_Hits_1_15=float(pp['AU_Hits_1_15'].mean()) if len(pp) else np.nan,
                AU_Hits_1_15_total=float(pp['AU_Hits_1_15'].sum()) if len(pp) else np.nan,
                head_hits_Keff=float(pp['head_hits_Keff'].sum()) if len(pp) else np.nan,
                HitRateMax=float(pp['HitRateMax'].mean()) if len(pp) else np.nan,
                EFMax=float(pp['EFMax'].mean()) if len(pp) else np.nan))
    A=pd.DataFrame(out)
    n_designs=int(per[per.method=='STILL_Zero']['n'].sum())
    n_pos=float(per[per.method=='STILL_Zero']['npos'].sum())
    n_targets=int(per['group_id'].nunique())
    n_targets_pos=int(posb['group_id'].nunique())
    n_targets_mixed=int(mixed['group_id'].nunique())
    A['n_designs']=n_designs; A['n_pos']=n_pos; A['n_targets']=n_targets
    A['n_targets_pos']=n_targets_pos; A['n_targets_mixed']=n_targets_mixed
    return A

def make_blocks():
    B=[]
    for mode in ['static','4a']:
        for subset in ['full','std1043']:
            prefix='' if subset=='full' else 'std1043_'
            for sn,cohs in SETS.items():
                B.append(dict(mode=mode,set_name=prefix+sn,cohorts=cohs,endpoint='label_binary',subset=subset))
            B.append(dict(mode=mode,set_name=prefix+'Cao',cohorts=['CAO'],endpoint='high100',subset=subset))
            B.append(dict(mode=mode,set_name=prefix+'Cao',cohorts=['CAO'],endpoint='cao_sc50_10nM',subset=subset))
            B.append(dict(mode=mode,set_name=prefix+'AN',cohorts=['AN'],endpoint='an_10nM',subset=subset))
    for ep in ['abg_binary','abg_high100','abg_10nM']:
        B.append(dict(mode='static',set_name='ABG',cohorts=['ABG'],endpoint=ep,subset='full'))
    return B

def main():
    cache=build_cache(F)
    print('cache built',len(cache),flush=True)
    # summary
    rows=[]
    for b in make_blocks():
        parts=[cache[(b['mode'],co,b['endpoint'],b['subset'])] for co in b['cohorts'] if (b['mode'],co,b['endpoint'],b['subset']) in cache]
        if not parts: continue
        per=pd.concat([p[0] for p in parts],ignore_index=True)
        top=pd.concat([p[1] for p in parts],ignore_index=True)
        if len(per)==0: continue
        A=aggregate_block(per,top)
        A['mode']=b['mode']; A['cohort_set']=b['set_name']; A['endpoint']=b['endpoint']; A['subset']=b['subset']
        A['cohorts']=','.join(b['cohorts'])
        rows.append(A)
    S=pd.concat(rows,ignore_index=True)
    epdef={'label_binary':'provided cohort label (AN binder_final; PB Kd<=10nM; CAO binder_400nM; WATSON/BENNETT Overath binary)',
           'high100':'CAO SC50 upper CI <=100 nM','abg_binary':'AbGround-VHH positive vs negative',
           'abg_high100':'AbGround-VHH KD<100 nM vs negative','abg_10nM':'AbGround-VHH KD<10 nM vs negative',
           'an_10nM':'AN KD<10 nM (positives; label=0 negatives set to 0)',
           'cao_sc50_10nM':'CAO SC50 upper 95% CI <=10 nM'}
    S['endpoint_definition']=S['endpoint'].map(epdef)
    rand=S[S['method']=='Random'][['mode','cohort_set','endpoint','subset','AUPRC']].rename(columns={'AUPRC':'random_auprc_on_mixed'}).drop_duplicates(['mode','cohort_set','endpoint','subset'])
    S=S.merge(rand,on=['mode','cohort_set','endpoint','subset'],how='left')
    S['random_auroc']=0.5
    S['method']=pd.Categorical(S['method'],categories=METHODS,ordered=True)
    S=S.sort_values(['mode','endpoint','subset','cohort_set','method','k'])
    S.to_csv(RESULTS/'still_v6_summary.csv',index=False)
    # per-target primary domains
    per_domains=[]; top_domains=[]
    domains=[('static','ALL5','label_binary','full'),('static','ALL5','label_binary','std1043'),
             ('4a','ALL5','label_binary','full'),('4a','ALL5','label_binary','std1043'),
             ('static','Cao','high100','full'),('static','Cao','high100','std1043'),
             ('static','Cao','cao_sc50_10nM','full'),('static','Cao','cao_sc50_10nM','std1043'),
             ('static','AN','an_10nM','full'),('static','AN','an_10nM','std1043'),
             ('static','ABG','abg_binary','full'),('static','ABG','abg_high100','full'),('static','ABG','abg_10nM','full')]
    for mode,cs,ep,subset in domains:
        parts=[cache[(mode,co,ep,subset)] for co in (SETS[cs] if cs in SETS else ['ABG']) if (mode,co,ep,subset) in cache]
        if not parts: continue
        per=pd.concat([p[0] for p in parts],ignore_index=True); top=pd.concat([p[1] for p in parts],ignore_index=True)
        per['domain']=f'{mode}_{ep}_{subset}'; top['domain']=f'{mode}_{ep}_{subset}'
        per_domains.append(per); top_domains.append(top)
    per=pd.concat(per_domains,ignore_index=True); top=pd.concat(top_domains,ignore_index=True)
    per.to_csv(RESULTS/'still_v6_per_target_metrics.csv',index=False)
    top.to_csv(RESULTS/'still_v6_per_target_topk.csv',index=False)
    print('summary/pertarget done',S.shape,per.shape,top.shape,flush=True)
    # recommendations
    recs=[]
    for (mode,cohort,label_col) in [('static',None,'label'),('4a',None,'label'),('static','ABG','label')]:
        ff=F[F['mode']==mode]
        if cohort: ff=ff[ff['cohort']==cohort]
        else: ff=ff[ff['cohort'].isin(DEV)]
        ff=ff[ff['eval_ok']==True]
        for (co,target),g in ff.groupby(['cohort','target']):
            gid=f'{co}|{target}'
            for method in ['STILL_Full','STILL_Zero','ipSAE']:
                col=SCORE_COLS[method]
                order=np.lexsort((np.arange(len(g)),-g[col].to_numpy(float)))
                gg=g.iloc[order].head(min(15,len(g)))
                for rank,(_,r) in enumerate(gg.iterrows(),1):
                    recs.append(dict(mode=mode,cohort=r['cohort'],target=r['target'],group_id=gid,method=method,rank=rank,
                                     uid=r['uid'],design_id=r['design_id'],score=float(r[col]),
                                     label=r.get('label',np.nan),label_high100=r.get('label_high100',np.nan)))
    pd.DataFrame(recs).to_csv(RESULTS/'still_v6_per_target_recommendations.csv',index=False)
    print('recs',len(recs),flush=True)
    # 4A audit
    st=F[(F['mode']=='static')&(F['cohort'].isin(DEV))][['cohort','design_id','S_k','pae_changed']].rename(columns={'S_k':'ipSAE_static','pae_changed':'pae_changed_static'})
    a4=F[(F['mode']=='4a')][['cohort','design_id','S_k','pae_changed']].rename(columns={'S_k':'ipSAE_4a','pae_changed':'pae_changed_4a'})
    audit=st.merge(a4,on=['cohort','design_id'],how='inner')
    audit['abs_diff']=(audit['ipSAE_4a']-audit['ipSAE_static']).abs()
    audit['ipSAE_differs']=audit['abs_diff']>1e-12
    audit.to_csv(RESULTS/'still_v6_4a_pae_audit.csv',index=False)
    pis=dict(n=len(audit),pae_changed_rows=int(audit['pae_changed_4a'].sum()),
             ipSAE_diff_rows=int(audit['ipSAE_differs'].sum()),ipSAE_identical_rows=int((~audit['ipSAE_differs']).sum()),
             max_abs_diff=float(audit['abs_diff'].max()),mean_abs_diff=float(audit['abs_diff'].mean()))
    with open(RESULTS/'still_v6_4a_pae_audit.json','w') as fh: json.dump(pis,fh,indent=2)
    print('4A audit',pis,flush=True)
    # 4A robustness
    static=F[(F['mode']=='static')&(F['cohort'].isin(DEV))].set_index(['cohort','design_id'])
    four=F[(F['mode']=='4a')].set_index(['cohort','design_id'])
    common=static.index.intersection(four.index)
    sub=static.loc[common].reset_index()
    robust=[]
    for (cohort,target),g in sub.groupby(['cohort','target']):
        idx=pd.MultiIndex.from_arrays([g['cohort'],g['design_id']])
        f4=four.loc[idx]
        for method,col in SCORE_COLS.items():
            a=g[col].to_numpy(float); b=f4[col].to_numpy(float)
            rho=float(spearmanr(a,b).correlation) if len(a)>=3 and np.std(a)>0 and np.std(b)>0 else np.nan
            kk=min(10,len(a))
            oa=np.argsort(-a,kind='stable')[:kk]; ob=np.argsort(-b,kind='stable')[:kk]
            overlap=len(set(oa.tolist())&set(ob.tolist()))/kk*100 if kk>0 else np.nan
            robust.append(dict(cohort=cohort,group_id=f'{cohort}|{target}',target=target,method=method,n=len(a),
                               spearman_static_4a=rho,top10_overlap_pct=overlap))
    R=pd.DataFrame(robust); R.to_csv(RESULTS/'still_v6_4a_robustness.csv',index=False)
    RS=R.groupby('method',as_index=False).agg(mean_spearman=('spearman_static_4a','mean'),median_spearman=('spearman_static_4a','median'),
                                              mean_top10_overlap_pct=('top10_overlap_pct','mean'),n_targets=('spearman_static_4a','count'))
    RS['method']=pd.Categorical(RS['method'],categories=[m for m in METHODS if m!='Random'],ordered=True)
    RS=RS.sort_values('method'); RS.to_csv(RESULTS/'still_v6_4a_robustness_summary.csv',index=False)
    RB=R.groupby(['cohort','method'],as_index=False).agg(mean_spearman=('spearman_static_4a','mean'),
                                                         mean_top10_overlap_pct=('top10_overlap_pct','mean'),
                                                         n_targets=('spearman_static_4a','count'))
    RB.to_csv(RESULTS/'still_v6_4a_robustness_by_cohort.csv',index=False)
    print(RS.to_string(index=False),flush=True)
    # pillar correlation
    pillars=['x1','x2','x3','x4','x5a','x5b']; names=['P1','P2','P3','P4','P5a','P5b']
    corr_rows=[]
    for mode in ['static','4a']:
        ff=F[(F['mode']==mode)&(F['cohort'].isin(DEV))].copy()
        for i,a in enumerate(pillars):
            for j,b in enumerate(pillars):
                corr_rows.append(dict(mode=mode,scope='pooled',pillar_a=names[i],pillar_b=names[j],rho=float(spearmanr(ff[a],ff[b],nan_policy='omit').correlation)))
        fc=ff.copy()
        for c in pillars: fc[c]=fc[c]-fc.groupby('group_id')[c].transform('mean')
        for i,a in enumerate(pillars):
            for j,b in enumerate(pillars):
                corr_rows.append(dict(mode=mode,scope='within_target_centered',pillar_a=names[i],pillar_b=names[j],rho=float(spearmanr(fc[a],fc[b],nan_policy='omit').correlation)))
    pd.DataFrame(corr_rows).to_csv(RESULTS/'still_v6_pillar_correlation.csv',index=False)
    print('pillar corr done',flush=True)
    # WTL
    W=[]
    def get_per(mode,cohorts,ep,subset='full'):
        parts=[cache[(mode,co,ep,subset)] for co in cohorts if (mode,co,ep,subset) in cache]
        return pd.concat([p[0] for p in parts],ignore_index=True)
    for mode in ['static','4a']:
        for sn,ep in [('ALL5','label_binary'),('nonCao','label_binary'),('PB+AN','label_binary'),('Cao','label_binary'),('AN','an_10nM'),('Cao','cao_sc50_10nM')]:
            perx=get_per(mode,SETS[sn],ep)
            for metric in ['AUPRC','Hits_10']:
                d=perx[(perx.npos>0)&(perx.npos<perx.n)] if metric=='AUPRC' else perx[perx.npos>0]
                for comp in ['STILL_Zero','STILL_Full']:
                    a=d[d.method==comp].set_index('group_id')[metric]; b=d[d.method=='ipSAE'].set_index('group_id')[metric]
                    j=pd.DataFrame({'m':a,'ip':b}).dropna(); diff=j['m']-j['ip']; n=len(j)
                    wins=int((diff>1e-12).sum()); losses=int((diff<-1e-12).sum()); ties=int(n-wins-losses)
                    try:
                        stat,pv=wilcoxon(diff.to_numpy()) if n>0 and diff.abs().sum()>0 else (np.nan,1.0)
                    except Exception: stat,pv=np.nan,np.nan
                    W.append(dict(mode=mode,cohort_set=sn,endpoint=ep,metric=metric,comparison=f'{comp} vs ipSAE',n_targets=n,
                                  wins=wins,ties=ties,losses=losses,mean_diff=float(diff.mean()) if n else np.nan,
                                  median_diff=float(diff.median()) if n else np.nan,
                                  wilcoxon_stat=float(stat) if np.isfinite(stat) else np.nan,p_value=float(pv) if np.isfinite(pv) else np.nan))
    perx=get_per('static',['ABG'],'abg_binary')
    for metric in ['AUPRC','Hits_10']:
        d=perx[(perx.npos>0)&(perx.npos<perx.n)] if metric=='AUPRC' else perx[perx.npos>0]
        for comp in ['STILL_Zero','STILL_Full']:
            a=d[d.method==comp].set_index('group_id')[metric]; b=d[d.method=='ipSAE'].set_index('group_id')[metric]
            j=pd.DataFrame({'m':a,'ip':b}).dropna(); diff=j['m']-j['ip']; n=len(j)
            wins=int((diff>1e-12).sum()); losses=int((diff<-1e-12).sum()); ties=int(n-wins-losses)
            try: stat,pv=wilcoxon(diff.to_numpy()) if n>0 and diff.abs().sum()>0 else (np.nan,1.0)
            except Exception: stat,pv=np.nan,np.nan
            W.append(dict(mode='static',cohort_set='ABG',endpoint='abg_binary',metric=metric,comparison=f'{comp} vs ipSAE',n_targets=n,
                          wins=wins,ties=ties,losses=losses,mean_diff=float(diff.mean()) if n else np.nan,median_diff=float(diff.median()) if n else np.nan,
                          wilcoxon_stat=float(stat) if np.isfinite(stat) else np.nan,p_value=float(pv) if np.isfinite(pv) else np.nan))
    W=pd.DataFrame(W); W.to_csv(RESULTS/'still_v6_wtl_wilcoxon.csv',index=False)
    print('WTL done',len(W),flush=True)
    # ablation compact
    abl=S[S.k.isin([1,10,15])].copy()
    rs=RS.set_index('method')
    abl['static_4a_mean_spearman']=abl['method'].astype(str).map(rs['mean_spearman'])
    abl['static_4a_mean_top10_overlap_pct']=abl['method'].astype(str).map(rs['mean_top10_overlap_pct'])
    abl.to_csv(RESULTS/'still_v6_ablation.csv',index=False)
    # plots
    def plot_curves(mode,set_name,outname,title,endpoints):
        fig,axes=plt.subplots(len(endpoints),2,figsize=(10,3.6*len(endpoints)),squeeze=False)
        colors={'STILL_Zero':'#1f77b4','STILL_Full':'#d62728','ipSAE':'#2ca02c','Random':'#7f7f7f'}
        for ei,(ep,ep_title) in enumerate(endpoints):
            subplot=S[(S['mode']==mode)&(S['cohort_set']==set_name)&(S['endpoint']==ep)&(S['subset']=='full')]
            for method in ['STILL_Zero','STILL_Full','ipSAE','Random']:
                d=subplot[subplot['method']==method].sort_values('k')
                if len(d)==0: continue
                axes[ei,0].plot(d['k'],d['macro_EF_at_k'],marker='o',ms=3,label=method,color=colors[method],lw=1.5)
                axes[ei,1].plot(d['k'],d['Hits_at_k'],marker='o',ms=3,label=method,color=colors[method],lw=1.5)
            axes[ei,0].set_title(ep_title+' -- macro EF@k'); axes[ei,1].set_title(ep_title+' -- Hits@k')
            axes[ei,0].set_xlabel('k'); axes[ei,1].set_xlabel('k')
            axes[ei,0].set_ylabel('macro EF@k'); axes[ei,1].set_ylabel('Hits@k (total)')
            axes[ei,0].set_xscale('log'); axes[ei,1].set_xscale('log')
            axes[ei,0].set_xticks(KS); axes[ei,1].set_xticks(KS)
            axes[ei,0].set_xticklabels([str(k) for k in KS]); axes[ei,1].set_xticklabels([str(k) for k in KS])
            axes[ei,0].axhline(1.0,ls='--',color='gray',lw=0.8); axes[ei,0].legend(fontsize=8)
        fig.suptitle(title,fontsize=12); fig.tight_layout(rect=[0,0,1,0.96]); fig.savefig(RESULTS/outname,dpi=300); plt.close(fig)
    plot_curves('static','ALL5','still_v6_curve_static_ALL5_EF_Hits.png','STILL v6.0 -- static ALL5',[('label_binary','label endpoint (5 cohorts)')])
    plot_curves('static','nonCao','still_v6_curve_static_nonCao_EF_Hits.png','STILL v6.0 -- static non-Cao 4 cohorts',[('label_binary','label endpoint')])
    plot_curves('4a','ALL5','still_v6_curve_4a_ALL5_EF_Hits.png','STILL v6.0 -- 4A rep1 ALL5',[('label_binary','label endpoint')])
    plot_curves('static','Cao','still_v6_curve_CAO_10nM_100nM.png','STILL v6.0 -- CAO SC50 <=10 nM and <100 nM',[('cao_sc50_10nM','CAO SC50 <=10 nM'),('high100','CAO <100 nM')])
    plot_curves('static','ABG','still_v6_curve_AbGround_pos_100nM.png','STILL v6.0 -- AbGround-VHH positive/negative and <100 nM',[('abg_binary','positive vs negative'),('abg_high100','<100 nM')])
    print('plots done',flush=True)

if __name__=='__main__': main()
