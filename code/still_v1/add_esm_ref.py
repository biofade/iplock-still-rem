import pandas as pd, numpy as np, hashlib
from pathlib import Path
BASE=Path(r'D:\dsh\downloads\STILL_V6'); DATA=BASE/'data'
M=pd.read_csv(DATA/'still_v6_manifest.csv')
scan=pd.read_csv(r'D:\dsh\work\still_v6\target_chain_scan.csv')
# group canonical single-chain target sequence
g=scan.groupby('group_id').agg(chain_seqs=('chain_seqs','first'),nchains=('target', 'size')).reset_index()
# target_seq per group from manifest
tseq=M.drop_duplicates('group_id').set_index('group_id')['target_seq'].astype(str).to_dict()
refs={}
for _,r in g.iterrows():
    gid=r['group_id']; ts=str(tseq[gid]); seqs=str(r['chain_seqs']).split('||')
    if len(seqs)==1:
        ref=ts
    else:
        L=len(seqs[0]); ok=all(len(x)==L for x in seqs) and len(ts)==len(seqs)*L and ts==seqs[0]*len(seqs)
        if ok:
            ref=seqs[0]
        else:
            # homogeneous check from scan
            if len(set(seqs))==1:
                ref=seqs[0]
            else:
                raise SystemExit(f'heteromer target requires per-chain refs: {gid}')
    refs[gid]=ref
M['esm_ref_seq']=M['group_id'].map(refs)
assert M['esm_ref_seq'].notna().all()
M['esm_ref_hash']=M['esm_ref_seq'].map(lambda s: hashlib.sha256(s.encode()).hexdigest())
M.to_csv(DATA/'still_v6_manifest.csv',index=False)
uniq=sorted(set(refs.values()))
with open(r'D:\dsh\work\still_v6\unique_esm_refs.fasta','w') as f:
    for s in uniq: f.write('>'+hashlib.sha256(s.encode()).hexdigest()[:16]+'\n'+s+'\n')
print('groups',len(refs),'unique refs',len(uniq), 'lengths', sorted(set(len(s) for s in uniq))[:5], max(len(s) for s in uniq))
print('manifest',M.shape,'ref hash',M['esm_ref_hash'].nunique())
print(M.groupby(['mode','cohort']).size().to_string())
