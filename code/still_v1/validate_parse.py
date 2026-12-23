import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ.setdefault(k,'1')
import sys, pandas as pd, pickle, time
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, r'D:\dsh\work\still_v6')
import still_v6_core as v6
_ESM=None; _M=None
def init(esm_path,man_path):
    global _ESM,_M
    _ESM=pickle.load(open(esm_path,'rb')); _M=pd.read_csv(man_path)
def one(uid):
    r=_M[_M['uid']==uid].iloc[0].to_dict()
    if r.get('plddt_path') is not None and str(r['plddt_path']).lower() in ('nan','none'): r['plddt_path']=None
    try:
        p=v6.parse_complex(r,_ESM,mode=str(r['mode']))
        return dict(uid=uid,ok=True,cohort=r['cohort'],target=r['target'],nB=p.nB,nT=p.nT,pae_mode=p.pae_mode,cov=p.target_map_coverage,map_ok=p.mapping_ok)
    except Exception as e:
        return dict(uid=uid,ok=False,cohort=r['cohort'],target=r['target'],err=f'{type(e).__name__}: {e}'[:300])
def main():
    M=pd.read_csv(r'D:\dsh\downloads\STILL_V6\data\still_v6_manifest.csv')
    M=M[(M['mode']=='static')&(M['eval_ok']==True)]
    uids=list(M['uid']); print('rows',len(uids),flush=True)
    rows=[]; t=time.time()
    with ProcessPoolExecutor(max_workers=6,initializer=init,initargs=(r'D:\dsh\downloads\STILL_V6\data\esm_mu_cache.pkl',r'D:\dsh\downloads\STILL_V6\data\still_v6_manifest.csv')) as ex:
        for i,x in enumerate(ex.map(one,uids,chunksize=32),1):
            rows.append(x)
            if i%1000==0: print(i,round(time.time()-t,1),flush=True)
    d=pd.DataFrame(rows); d.to_csv(r'D:\dsh\work\still_v6\validate_parse.csv',index=False)
    print('ok',d.ok.mean(),'n',len(d),'errs',int((~d.ok).sum()), 'cov<1', int((d['cov']<1).sum()) if 'cov' in d else 0)
    if (~d.ok).any(): print(d[~d.ok].head(20).to_string())
    print('modes',d.pae_mode.value_counts().to_dict())
if __name__=='__main__': main()
