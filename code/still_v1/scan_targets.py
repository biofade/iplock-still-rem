import sys, pandas as pd, numpy as np, hashlib, time
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, r'D:\dsh\work\still_v6')
import still_v6_core as v6
M=pd.read_csv(r'D:\dsh\downloads\STILL_V6\data\still_v6_manifest.csv')
M=M[(M['mode']=='static')].copy()
def one(rec):
    try:
        chains=v6.read_protein_chains(rec['cif'])
        bid=v6._best_chain_indices(chains, rec['binder_seq'])
        tids=[i for i in range(len(chains)) if i not in set(bid)]
        bnd=[chains[i] for i in bid]; tg=[chains[i] for i in tids]
        tg=v6._target_order(tg,bnd)
        return dict(uid=rec['uid'],cohort=rec['cohort'],target=rec['target'],group_id=rec['group_id'],
                    nB=sum(chains[i].n_res for i in bid), nT=sum(c.n_res for c in tg),
                    chain_seqs='||'.join(c.seq for c in tg))
    except Exception as e:
        return dict(uid=rec['uid'],cohort=rec['cohort'],target=rec['target'],group_id=rec['group_id'],err=f'{type(e).__name__}: {e}'[:200])
def main():
    rows=[]; t=time.time()
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i,r in enumerate(ex.map(one, M.to_dict('records'), chunksize=32),1):
            rows.append(r)
            if i%1000==0: print(i, time.time()-t, flush=True)
    d=pd.DataFrame(rows)
    d.to_csv(r'D:\dsh\work\still_v6\target_chain_scan.csv',index=False)
    print('done',d.shape,time.time()-t, 'err',int(d['err'].notna().sum()) if 'err' in d else 0)
    uniq=set()
    for s in d['chain_seqs'].dropna():
        for x in s.split('||'):
            if x: uniq.add(x)
    print('unique target chain seqs',len(uniq),'total len',sum(len(x) for x in uniq))
    g=d.groupby('group_id')['chain_seqs'].nunique()
    print('groups with multiple chain_seq sets', int((g>1).sum()), 'of', len(g))
    if (g>1).any():
        for gid in g[g>1].index[:10]:
            print(gid, d[d.group_id==gid]['chain_seqs'].value_counts().to_dict())
    with open(r'D:\dsh\work\still_v6\unique_target_chains.fasta','w') as f:
        for i,s in enumerate(sorted(uniq,key=lambda x:(len(x),hashlib.md5(x.encode()).hexdigest()))):
            f.write(f'>{hashlib.sha256(s.encode()).hexdigest()[:16]}\n{s}\n')
    print(d.groupby('cohort').agg(n=('uid','size'),nt=('nT','sum')).to_string())
if __name__=='__main__': main()
