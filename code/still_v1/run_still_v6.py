import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(k,'1')
import argparse, json, math, pickle, sys, time, traceback, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

WORK=Path(r'D:\dsh\work\still_v6')
BASE=Path(r'D:\dsh\downloads\STILL_V6')
DATA=BASE/'data'; RESULTS=BASE/'results'; GROUPS=WORK/'groups'
GROUPS.mkdir(parents=True,exist_ok=True); RESULTS.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(WORK))
import still_v6_core as v6

_ESM=None; _MAN=None
def _init_worker(esm_path, manifest_path):
    global _ESM,_MAN
    with open(esm_path,'rb') as f: _ESM=pickle.load(f)
    _MAN=pd.read_csv(manifest_path)

def _prep_row(rec):
    # pandas NaN -> None for paths
    r=rec.to_dict()
    if 'plddt_path' in r and (r['plddt_path'] is None or (isinstance(r['plddt_path'],float) and math.isnan(r['plddt_path']))):
        r['plddt_path']=None
    return r

def _row_meta(r):
    keys=['uid','mode','cohort','design_id','job_id','target','dataset_key','group_id','label','label_binder','label_high100','label_10nM','label_status','in_std1043','eval_ok','kd_nM','kd_source','source_group','sc50_ci_lb_nM','sc50_ci_ub_nM','tseq_hash']
    return {k:(r[k].item() if hasattr(r[k],'item') else r[k]) for k in keys if k in r}

def process_group(payload):
    key,uids=payload
    t0=time.time()
    sub=_MAN[_MAN['uid'].isin(set(uids))]
    rows=[]
    errors=[]
    for rec in sub.to_dict('records'):
        try:
            r=_prep_row(pd.Series(rec))
            f=v6.complex_feature_row(r,_ESM,mode=str(r['mode']))
            out=_row_meta(r); out.update({k:v for k,v in f.items() if not isinstance(v,np.ndarray)})
            out['pbind']=f['pbind']; out['caT']=f['caT']; out['mu']=f['mu']
            rows.append(out)
        except Exception as e:
            errors.append(dict(uid=rec['uid'],err=f'{type(e).__name__}: {e}'))
    if errors:
        return dict(key=key, n=len(rows), errors=errors, sec=time.time()-t0)
    v6.finalize_group(rows)
    clean=[]; diag=None
    for f in rows:
        d={k:v for k,v in f.items() if k not in ('pbind','caT','mu','_Lplus') and not isinstance(v,np.ndarray)}
        clean.append(d)
        if diag is None:
            diag=dict(group_key=key, mode=f['mode'], cohort=f['cohort'], group_id=f['group_id'],
                      target=f['target'], N_pool=int(f['N_pool']), N_ref=int(f['N_ref']),
                      Q25_S=float(f['Q25_S']), Q90_S=float(f['Q90_S']), Delta_S=float(f['Delta_S']),
                      phi_sat=float(f['phi_sat']), rho_sat=float(f['rho_sat']),
                      beta_lock=float(f['beta_lock']), Lambda_phys=float(f['Lambda_phys']),
                      D_epi=float(f['D_epi']), alpha_epi=float(f['alpha_epi']))
    outpath=GROUPS/(hashlib.md5(key.encode()).hexdigest()+'.pkl')
    with open(outpath,'wb') as fh: pickle.dump(clean,fh,protocol=4)
    return dict(key=key, n=len(clean), errors=[], sec=time.time()-t0, diag=diag, path=str(outpath))

def smoke_one(uid):
    rec=_MAN[_MAN['uid']==uid].iloc[0].to_dict()
    rec=_prep_row(pd.Series(rec))
    import psutil
    pproc=psutil.Process(os.getpid())
    t0=time.perf_counter()
    p=v6.parse_complex(rec,_ESM,mode=str(rec['mode']))
    f=v6.compute_gap(p)
    dt=time.perf_counter()-t0
    rss=pproc.memory_info().rss/1e9
    ref=official_ipsae_reference(p.pae,p.nB,p.nT)
    return dict(uid=uid, mode=rec['mode'], cohort=rec['cohort'], target=rec['target'], design_id=rec['design_id'],
                nB=int(p.nB), nT=int(p.nT), sec=dt, rss_gb=rss,
                S_k=float(f['S_k']), ref_ipSae=float(ref), abs_diff=abs(float(f['S_k'])-float(ref)),
                target_mu_cov=float(p.target_map_coverage), esm_ok=bool(p.mapping_ok and p.target_map_coverage>=1-1e-12),
                pae_mode=p.pae_mode, x1=float(f['x1']), x2=float(f['x2']), x3=float(f['x3']) if 'x3' in f else np.nan,
                x4=float(f['x4']), u_elec=float(f['u_elec']), u_kon=float(f['u_kon']), u_koff=float(f['u_koff']),
                clash=int(f['clash']), sum_c=float(f['sum_c']), median_pae=float(f['median_pae']),
                finite=bool(np.isfinite([f['S_k'],f['x1'],f['x2'],f['x4'],f['u_elec'],f['u_kon'],f['u_koff'],f['sum_c'],f['median_pae'],f['target_mu_cov']]).all() and np.isfinite(p.target_mu).all() and np.isfinite(f['pbind']).all()))

def official_ipsae_reference(pae,nB,nT,cut=10.0):
    P=np.asarray(pae,float)
    def direction(a0,a1,b0,b1):
        sub=P[a0:a1,b0:b1]
        valid=sub<cut
        n=valid.sum(axis=1)
        if not n.any(): return 0.0
        d0=np.maximum(1.0,1.24*(np.maximum(n,16)-15)**(1.0/3.0)-1.8)
        vals=[]
        for i in range(sub.shape[0]):
            m=valid[i]
            if m.any(): vals.append(float((1.0/(1.0+(sub[i,m]/d0[i])**2)).mean()))
            else: vals.append(0.0)
        return max(vals)
    return min(direction(0,nB,nB,nB+nT),direction(nB,nB+nT,0,nB))

def select_smoke(M, n=50):
    M=M[M['eval_ok']==True].copy()
    static=M[M['mode']=='static']
    wanted=[('AN','Nipah-G'),('AN','EGFR'),('AN','Cas9'),('PB','nipah-glycoprotein-g'),('PB','egfr'),('CAO','EGFR'),('CAO','FGFR2'),('CAO','VirB8'),('WATSON','IL7Ra'),('WATSON','Pdl1'),('BENNETT','IL2Ra'),('ABG','IL-7Ralpha'),('ABG','PD-L1'),('ABG','Target X'),('AN','15-PGDH'),('AN','TNFa'),('PB','sars-cov-2-rbd'),('CAO','SARS_CoV2_RBD'),('WATSON','InsulinR'),('AN','IL-7Ra')]
    chosen=[]
    for coh,tgt in wanted:
        sub=static[(static['cohort']==coh)&(static['target']==tgt)]
        if len(sub):
            chosen.append(sub.iloc[0]['uid'])
            if len(sub)>1: chosen.append(sub.iloc[1]['uid'])
    chosen=list(dict.fromkeys(chosen))
    if len(chosen)>n: chosen=chosen[:n]
    # add 10 4A rows from already chosen design ids (same designs, 4A mode)
    dev4=M[M['mode']=='4a']
    added=0
    for uid in list(chosen):
        if len(chosen)>=n: break
        parts=uid.split('|')
        uid4=f'dev|{parts[1]}|{parts[2]}|4a'
        if uid4 in set(dev4['uid']) and uid4 not in chosen:
            chosen.append(uid4); added+=1
            if added>=10: break
    rng=np.random.default_rng(20261217)
    rest=[u for u in M['uid'] if u not in set(chosen)]
    if len(chosen)<n:
        pick=list(rng.choice(rest,size=min(n-len(chosen),len(rest)),replace=False))
        chosen+=pick
    return chosen

def run_smoke(args):
    M=pd.read_csv(DATA/'still_v6_manifest.csv')
    uids=select_smoke(M,50)
    print('smoke rows',len(uids),flush=True)
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(str(DATA/'esm_mu_cache.pkl'),str(DATA/'still_v6_manifest.csv'))) as ex:
        futs=[ex.submit(smoke_one,u) for u in uids]
        for i,f in enumerate(as_completed(futs),1):
            rows.append(f.result())
            if i%10==0: print('smoke',i,flush=True)
    d=pd.DataFrame(rows).sort_values(['cohort','target','design_id'])
    d.to_csv(RESULTS/'still_v6_smoke_qa.csv',index=False)
    gate=dict(n=len(d), mean_sec=float(d.sec.mean()), max_sec=float(d.sec.max()), median_sec=float(d.sec.median()),
              max_rss_gb=float(d.rss_gb.max()), n_nan=int((~d.finite).sum()), min_esm_cov=float(d.target_mu_cov.min()),
              esm_ok_rate=float(d.esm_ok.mean()), max_ipsae_abs_diff=float(d.abs_diff.max()),
              mean_rss_gb=float(d.rss_gb.mean()),
              pass_speed=bool(d.sec.mean()<2.0), pass_mem=bool(d.rss_gb.max()<1.5), pass_nan=bool(d.finite.all()),
              pass_esm=bool(d.esm_ok.all() and d.target_mu_cov.min()>=1-1e-12), pass_ipsae=bool(d.abs_diff.max()<1e-6))
    gate['pass_all']=bool(all(gate[k] for k in ['pass_speed','pass_mem','pass_nan','pass_esm','pass_ipsae']))
    with open(RESULTS/'still_v6_smoke_gate.json','w') as f: json.dump(gate,f,indent=2)
    print(json.dumps(gate,indent=2),flush=True)
    if not gate['pass_all']:
        raise SystemExit('SMOKE GATE FAILED')
    return gate

def run_full(args):
    M=pd.read_csv(DATA/'still_v6_manifest.csv')
    M=M[M['eval_ok']==True].copy()
    # remove stale group outputs from any earlier partial run
    for p in GROUPS.glob('*.pkl'):
        try:
            p.unlink()
        except Exception:
            pass
    # groups by mode+group_id
    tasks=[]
    for (mode,gid),sub in M.groupby(['mode','group_id']):
        tasks.append((mode+'|'+gid,list(sub['uid'])))
    tasks.sort(key=lambda x:-len(x[1]))
    print('groups',len(tasks),'rows',sum(len(t[1]) for t in tasks),flush=True)
    if args.limit_groups:
        tasks=tasks[:args.limit_groups]
    diags=[]; errs=[]; t0=time.time(); done=0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(str(DATA/'esm_mu_cache.pkl'),str(DATA/'still_v6_manifest.csv'))) as ex:
        futs={ex.submit(process_group,t):t for t in tasks}
        for f in as_completed(futs):
            res=f.result(); done+=1
            if res.get('errors'):
                errs.extend(res['errors']); print('ERROR group',res['key'],res['errors'][:2],flush=True)
            if res.get('diag'): diags.append(res['diag'])
            if done%5==0 or done==len(tasks):
                print('done groups',done,'/',len(tasks),'rows',res['n'],'elapsed',round(time.time()-t0,1),flush=True)
    if errs:
        pd.DataFrame(errs).to_csv(RESULTS/'still_v6_feature_errors.csv',index=False)
        raise SystemExit(f'{len(errs)} feature errors; see results/still_v6_feature_errors.csv')
    pd.DataFrame(diags).to_csv(RESULTS/'still_v6_diagnostics_phase.csv',index=False)
    # assemble
    allrows=[]
    for p in sorted(GROUPS.glob('*.pkl')):
        with open(p,'rb') as fh:
            allrows.extend(pickle.load(fh))
    F=pd.DataFrame(allrows)
    F.to_csv(RESULTS/'still_v6_all_features.csv',index=False)
    for mode,name in [('static','static'),('4a','4a'),('static','abground')]:
        if name=='abground':
            sub=F[(F['mode']=='static')&(F['cohort']=='ABG')]
        else:
            sub=F[F['mode']==mode]
            if name=='static': sub=sub[sub['cohort']!='ABG']
        sub.to_csv(RESULTS/f'still_v6_features_{name}.csv',index=False)
    print('features written',F.shape,flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('stage',choices=['smoke','full']); ap.add_argument('--workers',type=int,default=4); ap.add_argument('--limit-groups',type=int,default=0)
    a=ap.parse_args()
    if a.stage=='smoke': run_smoke(a)
    else: run_full(a)

if __name__=='__main__': main()
