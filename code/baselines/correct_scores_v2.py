"""Derive v2 baseline score tables: fix ranking_confidence to 0.8*ipTM + 0.2*pTM.

All other v1 score columns are copied unchanged.  The old v1 ranking_confidence
was equal to Boltz's confidence_score (empirically 0.8*complex_pLDDT+0.2*ipTM),
not the standard ranking-confidence definition.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FILES = ['dev_static_baselines.csv', 'dev_4a_baselines.csv', 'external_5820_baselines.csv']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default='')
    a = ap.parse_args()
    src = Path(a.source) if a.source else (Path(r'D:\dsh\downloads\frozen_baselines_v1_superseded\scores')
                                           if Path(r'D:\dsh\downloads\frozen_baselines_v1_superseded\scores').exists()
                                           else Path(r'D:\dsh\downloads\frozen_baselines\scores'))
    outdir = ROOT / 'results'
    outdir.mkdir(parents=True, exist_ok=True)
    audit = []
    for fn in FILES:
        p = src / fn
        if not p.exists():
            raise SystemExit(f'missing source {p}')
        d = pd.read_csv(p, low_memory=False)
        old = pd.to_numeric(d['ranking_confidence'], errors='coerce')
        iptm = pd.to_numeric(d['ipTM'], errors='coerce')
        ptm = pd.to_numeric(d['ptm'], errors='coerce')
        new = np.where(np.isfinite(iptm) & np.isfinite(ptm), 0.8 * iptm + 0.2 * ptm, np.nan)
        d['ranking_confidence'] = new
        d.to_csv(outdir / fn, index=False)
        au = pd.DataFrame(dict(uid=d['uid'], cohort=d['cohort'], mode=d['mode'], design_id=d['design_id'],
                               target=d['target'], ipTM=iptm, ptm=ptm,
                               ranking_confidence_v1=old, ranking_confidence_v2=new,
                               confidence_score=pd.to_numeric(d['confidence_score'], errors='coerce')))
        audit.append(au)
        print(fn, 'rows', len(d), 'finite ipTM', int(np.isfinite(iptm).sum()),
              'finite old_rc', int(np.isfinite(old).sum()), 'finite new_rc', int(np.isfinite(new).sum()),
              'old==confidence_score', float(np.mean(np.isclose(old, d['confidence_score'], equal_nan=True))) if 'confidence_score' in d else np.nan,
              'max|new-old|', float(np.nanmax(np.abs(new - old))) if np.isfinite(new).any() else np.nan)
    A = pd.concat(audit, ignore_index=True)
    A.to_csv(ROOT / 'ranking_confidence_recomputed.csv', index=False)
    print('wrote', ROOT / 'results', 'audit', ROOT / 'ranking_confidence_recomputed.csv')


if __name__ == '__main__':
    main()
