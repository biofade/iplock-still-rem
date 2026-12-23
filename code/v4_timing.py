import pandas as pd, numpy as np, json, time, importlib.util
from pathlib import Path
B=Path(r"D:\dsh\cache\tmp\iplock_paper\paper_data_bundle")
dev=pd.read_csv(B/r"02_core_results/per_complex/dev_static_5350_method_scores.csv")
man=pd.read_csv(r"D:\dsh\downloads\STILL_V6\data\still_v6_manifest.csv",usecols=['uid','pae','pae_format'])
x=dev[['uid','nB','nT']].merge(man,on='uid',how='left')
s=x[x.pae.notna()].sample(400,random_state=20261218).reset_index(drop=True)
spec=importlib.util.spec_from_file_location('im',B/r'07_reproducibility_and_audit/iplock_minimal.py'); im=importlib.util.module_from_spec(spec); spec.loader.exec_module(im)
def extract(obj,n):
    if isinstance(obj,dict):
        for key in ['predicted_aligned_error','pae','PAE']:
            if key in obj: return np.asarray(obj[key],dtype=float)
        for v in obj.values():
            a=extract(v,n)
            if a is not None: return a
    if isinstance(obj,list):
        if len(obj)==n:
            try:
                a=np.asarray(obj,dtype=float)
                if a.ndim==2 and a.shape==(n,n): return a
            except Exception: pass
        for v in obj:
            a=extract(v,n)
            if a is not None: return a
    return None
times=[]; vals=[]; formats=[]; skipped=0
for _,r in s.iterrows():
    if len(times)>=100: break
    n=int(r.nB)+int(r.nT)
    try:
        if str(r.pae_format)=='npz':
            z=np.load(r.pae,allow_pickle=True)
            key='pae' if 'pae' in z.files else z.files[0]
            pae=np.asarray(z[key],dtype=float)
        else:
            obj=json.load(open(r.pae,encoding='utf-8'))
            pae=extract(obj,n)
        if pae is None or pae.shape!=(n,n):
            skipped+=1; continue
        t0=time.perf_counter(); v=im.ipLock(pae,int(r.nB),int(r.nT)); dt=(time.perf_counter()-t0)*1000
        times.append(dt); vals.append(v); formats.append(r.pae_format)
    except Exception as e:
        skipped+=1; continue
times=np.asarray(times)
print('n',len(times),'skipped',skipped,'mean',times.mean(),'median',np.median(times),'p95',np.percentile(times,95),'max',times.max(),'min',times.min(),'formats',pd.Series(formats).value_counts().to_dict())
try:
    import psutil; rss=psutil.Process().memory_info().rss/1024/1024
except Exception: rss=None
print('rss',rss)
json.dump({'n':len(times),'mean_ms':float(times.mean()),'median_ms':float(np.median(times)),'p95_ms':float(np.percentile(times,95)),'max_ms':float(times.max()),'min_ms':float(times.min()),'rss_mb':rss,'formats':pd.Series(formats).value_counts().to_dict(),'skipped':skipped},open(r'D:\dsh\cache\tmp\iplock_paper\work\v4_direct_timing.json','w'),indent=2)
