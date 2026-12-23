"""Run all 14 CPU baselines + confidence baselines on the unified 16,520 manifest.

Usage:
  python run_all_baselines.py --workers 4                 # full run (resumable)
  python run_all_baselines.py --workers 2 --smoke 50      # smoke gate
"""
from __future__ import annotations
import os
for _k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(_k, '1')
import argparse, json, math, pickle, sys, time, traceback
from pathlib import Path
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

CODE = Path(__file__).resolve().parent
BASE = CODE.parent
OUT = BASE / 'results'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(CODE))
import baselines_core as bc
import still_v7_core as v7

BASELINES = ['ipTM', 'ranking_confidence', 'confidence_score', 'neg_pAE_interaction', 'neg_min_pAE',
             'interface_pLDDT', 'binder_pLDDT', 'ipSAE_min', 'ipSAE_max', 'pDockQ', 'pDockQ2',
             'dSASA', 'interface_contacts_8A', 'interface_hbonds', 'neg_clash_count']


def _prep(rec):
    r = dict(rec)
    for k in ['plddt_path', 'confidence_path', 'binder_seq', 'target_seq', 'pae_format']:
        v = r.get(k)
        if v is None or (isinstance(v, float) and math.isnan(v)) or str(v) in ('nan', 'None', ''):
            r[k] = None if k not in ('pae_format',) else 'npz'
    return r


def _ipsae_ref_block(pae_dir, cut=10.0):
    """Independent ipSAE reference formula (no still_v7_core scoring call)."""
    pae_dir = np.asarray(pae_dir, float)
    valid = pae_dir < cut
    n = valid.sum(axis=1)
    d0 = np.maximum(1.0, 1.24 * (np.maximum(n, 16.0) - 15.0) ** (1.0 / 3.0) - 1.8)
    ptm = 1.0 / (1.0 + (pae_dir / d0[:, None]) ** 2)
    rows = np.where(valid, ptm, 0.0).sum(axis=1) / np.maximum(n, 1)
    return float(rows.max()) if len(rows) else 0.0


def _work(rec):
    t0 = time.time()
    try:
        import psutil
        _rss0 = psutil.Process().memory_info().rss / 1e6
    except Exception:
        _rss0 = np.nan
    try:
        r = _prep(rec)
        mode = str(r['mode'])
        p = v7.parse_complex(r, {}, mode=mode)
        vals = bc.compute_baselines(p, r.get('confidence_path'))
        ref_min = min(_ipsae_ref_block(p.pae[:p.nB, p.nB:]), _ipsae_ref_block(p.pae[p.nB:, :p.nB]))
        vals['_ipsae_ref_min'] = ref_min
        vals['_ipsae_absdiff'] = abs(ref_min - vals['ipSAE_min'])
        meta = dict(uid=r['uid'], subset=r.get('subset'), pool=r.get('pool'), cohort=r.get('cohort'),
                    mode=mode, design_id=r.get('design_id'), job_id=r.get('job_id'), target=r.get('target'),
                    label=r.get('label'), label_high100=r.get('label_high100'), label_10nM=r.get('label_10nM'),
                    in_std1043=r.get('in_std1043'), score=r.get('score'), score_name=r.get('score_name'),
                    label_status=r.get('label_status'))
        meta.update(vals)
        meta['_sec'] = round(time.time() - t0, 3)
        meta['_err'] = ''
        try:
            import psutil
            meta['_rss_mb'] = round(psutil.Process().memory_info().rss / 1e6, 1)
        except Exception:
            meta['_rss_mb'] = np.nan
        return meta
    except Exception as e:
        return dict(uid=rec.get('uid'), subset=rec.get('subset'), pool=rec.get('pool'), cohort=rec.get('cohort'),
                    mode=rec.get('mode'), design_id=rec.get('design_id'), _err=f'{type(e).__name__}: {e}',
                    _sec=round(time.time() - t0, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--smoke', type=int, default=0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--chunk', type=int, default=200)
    a = ap.parse_args()
    man = pd.read_csv(BASE / 'baselines_manifest.csv')
    if a.smoke:
        # deterministic stratified smoke: dev static 2/cohort, dev 4a 1/cohort, external 5/pool
        rng = np.random.default_rng(20261218)
        parts = []
        for co in ['AN', 'PB', 'CAO', 'WATSON', 'BENNETT']:
            for mode, n in [('static', 3), ('4a', 1)]:
                d = man[(man['subset'] == 'dev') & (man['cohort'] == co) & (man['mode'] == mode)]
                parts.append(d.sample(n=min(n, len(d)), random_state=int(rng.integers(1_000_000))))
        for co in man[man['subset'] == 'external']['cohort'].dropna().unique():
            d = man[(man['subset'] == 'external') & (man['cohort'] == co)]
            parts.append(d.sample(n=min(5, len(d)), random_state=int(rng.integers(1_000_000))))
        sel = pd.concat(parts, ignore_index=True).drop_duplicates('uid')
        tag = a.tag or f'smoke{a.smoke}'
        part_path = OUT / f'baselines_partial_{tag}.csv'
        if part_path.exists():
            part_path.unlink()
    else:
        sel = man
        tag = a.tag or 'full'
        part_path = OUT / f'baselines_partial_{tag}.csv'
        if part_path.exists():
            done = set(pd.read_csv(part_path, usecols=['uid'])['uid'].astype(str))
        else:
            done = set()
        if done:
            sel = sel[~sel['uid'].astype(str).isin(done)]
        print('resume: done', len(done), 'remaining', len(sel), flush=True)
    recs = sel.to_dict('records')
    print('rows to run', len(recs), 'workers', a.workers, flush=True)
    t0 = time.time()
    results = []
    errs = []
    all_rows = []
    n_done = 0
    # process in chunks to keep memory bounded and checkpoint frequently
    for c0 in range(0, len(recs), a.chunk):
        chunk = recs[c0:c0 + a.chunk]
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(_work, r) for r in chunk]
            for f in as_completed(futs):
                res = f.result()
                n_done += 1
                if res.get('_err'):
                    errs.append(res)
                else:
                    all_rows.append(res)
                if n_done % 20 == 0 or n_done == len(recs):
                    print(f'done {n_done}/{len(recs)} elapsed {round(time.time()-t0,1)}', flush=True)
        if all_rows:
            df = pd.DataFrame(all_rows)
            if part_path.exists():
                old = pd.read_csv(part_path)
                df = pd.concat([old, df], ignore_index=True).drop_duplicates('uid', keep='last')
            df.to_csv(part_path, index=False)
            print('checkpoint', part_path, df.shape, 'errors', len(errs), flush=True)
    if errs:
        pd.DataFrame(errs).to_csv(OUT / f'baselines_errors_{tag}.csv', index=False)
        print('ERRORS', len(errs), flush=True)
        for e in errs[:5]:
            print(e, flush=True)
    # final split by plan files
    df = pd.read_csv(part_path)
    if a.smoke:
        print('SMOKE DONE', df.shape, 'errors', len(errs), flush=True)
        print(df.groupby(['subset', 'cohort', 'mode']).size().to_string())
        return
    dev_s = df[(df['subset'] == 'dev') & (df['mode'] == 'static')].copy()
    dev_4 = df[(df['subset'] == 'dev') & (df['mode'] == '4a')].copy()
    ext = df[df['subset'] == 'external'].copy()
    dev_s.to_csv(OUT / 'dev_static_baselines.csv', index=False)
    dev_4.to_csv(OUT / 'dev_4a_baselines.csv', index=False)
    ext.to_csv(OUT / 'external_5820_baselines.csv', index=False)
    print('WROTE splits', dev_s.shape, dev_4.shape, ext.shape, 'errors', len(errs), flush=True)


if __name__ == '__main__':
    main()
