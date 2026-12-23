import os, sys, pickle, hashlib, time, argparse
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('HF_HOME', r'D:\dsh\cache\hf')
import numpy as np, torch
from esm.pretrained import esm2_t12_35M_UR50D

def read_fasta(p):
    seqs={}
    name=None; buf=[]
    for line in open(p):
        line=line.strip()
        if not line: continue
        if line.startswith('>'):
            if name is not None: seqs[name]=''.join(buf)
            name=line[1:].split()[0]; buf=[]
        else: buf.append(line)
    if name is not None: seqs[name]=''.join(buf)
    return seqs

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--fasta',required=True); ap.add_argument('--out',required=True); ap.add_argument('--limit',type=int,default=0)
    a=ap.parse_args()
    fasta=read_fasta(a.fasta)
    seqs=list(fasta.values())
    if a.limit: seqs=seqs[:a.limit]
    out=Path(a.out)
    cache={}
    if out.exists():
        try:
            cache=pickle.load(open(out,'rb'))
            print('loaded existing',len(cache),flush=True)
        except Exception: cache={}
    torch.set_num_threads(4)
    model, alphabet=esm2_t12_35M_UR50D(); model.eval()
    bc=alphabet.get_batch_converter()
    idx=[alphabet.get_idx(x) for x in 'ACDEFGHIKLMNPQRSTVWY']
    t0=time.time(); n=0
    for seq in seqs:
        h=hashlib.sha256(seq.encode()).hexdigest()
        if h in cache: continue
        if len(seq)==0: continue
        _,_,tok=bc([('x',seq)])
        with torch.no_grad():
            logits=model(tok)['logits'][0,1:1+len(seq)]
            probs=torch.softmax(logits[:,idx],dim=-1)
            ent=-(probs*probs.clamp_min(1e-12).log()).sum(-1)
            mu=(-ent).cpu().numpy().astype(np.float32)
        if not np.isfinite(mu).all():
            mu=np.nan_to_num(mu,nan=0.0)
        cache[h]=mu; cache['seq:'+h]=seq
        n+=1
        if n%10==0: print('done',n,'elapsed',round(time.time()-t0,1),'len',len(seq),flush=True)
        if n%25==0:
            pickle.dump(cache,open(out,'wb'))
    pickle.dump(cache,open(out,'wb'))
    print('wrote',out,'entries',len([k for k in cache if not k.startswith('seq:')]),'elapsed',time.time()-t0,flush=True)

if __name__=='__main__': main()
