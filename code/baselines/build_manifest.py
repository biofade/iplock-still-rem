"""Build the unified 16,520-complex manifest for the baselines freeze plan.

Dev: 5,350 static + 5,350 4A rows for AN/PB/CAO/WATSON/BENNETT (AbGround comes
from the external manifest only, so the 11,148 STILL rows are not double counted).
External: 5,820 Boltz-2 rows (6 pools).
"""
import os, json
from pathlib import Path
import numpy as np, pandas as pd

OUT = Path(__file__).resolve().parent.parent
OUT.mkdir(parents=True, exist_ok=True)
DEV_MAN = Path(r'D:\dsh\downloads\STILL_V6\data\still_v6_manifest.csv')
EXT_DIR = Path(r'D:\dsh\downloads\GAUGE_v2_Boltz2_PAE_2026-12-16')

POOL_MAP = {
    'abground_vhh': 'ABG',
    'benchbench_vhh': 'BENCHBENCH',
    'bindinggym_bh3': 'BINDINGGYM',
    'egfr_r2': 'EGFR_R2',
    'pdbench_task008': 'PDBENCH',
    'scorpion_toxin': 'SCORPION',
}


def dev_conf_path(row):
    if row['cohort'] not in ('CAO', 'WATSON', 'BENNETT'):
        return None
    p = Path(str(row['cif']))
    parts = list(p.parts)
    if 'cif' not in parts:
        return None
    idx = parts.index('cif')
    parts[idx] = 'confidence'
    q = Path(*parts).with_suffix('.json')
    return str(q) if q.exists() else None


def build_dev():
    m = pd.read_csv(DEV_MAN)
    m = m[(m['eval_ok'] == True) & (m['cohort'] != 'ABG')].copy()
    m['subset'] = 'dev'
    m['pool'] = m['cohort']
    m['confidence_path'] = m.apply(dev_conf_path, axis=1)
    # derived endpoints (same conventions as v6/v7 evaluators)
    kd = pd.to_numeric(m['kd_nM'], errors='coerce')
    ub = pd.to_numeric(m['sc50_ci_ub_nM'], errors='coerce')
    m['label_an_10nM'] = np.where(m['cohort'] == 'AN', np.where(kd < 10, 1.0, 0.0), np.nan)
    m['label_cao_sc50_10nM'] = np.where(m['cohort'] == 'CAO', np.where(ub <= 10, 1.0, 0.0), np.nan)
    m['label_cao_sc50_high100'] = np.where(m['cohort'] == 'CAO', np.where(ub <= 100, 1.0, 0.0), np.nan)
    m['score'] = np.nan
    m['score_name'] = np.nan
    m['score_direction'] = np.nan
    m['KD_nM_raw'] = kd
    m['log10_KD_nM'] = np.where(kd > 0, np.log10(kd), np.nan)
    m['pae_format'] = m['pae_format'].fillna('json')
    return m


def build_external():
    m = pd.read_csv(EXT_DIR / 'GAUGE_PAE_manifest.csv')
    lab = pd.read_csv(EXT_DIR / 'labels_master.csv')
    x = m.merge(lab[['job_id', 'pool', 'design_id', 'target', 'label_status', 'binder', 'KD_nM',
                     'log10_KD_nM', 'score_name', 'score', 'cyclic']], on=['job_id', 'pool', 'design_id', 'target'],
                how='left', suffixes=('', '_lab'))
    x['cohort'] = x['pool'].map(POOL_MAP)
    x['subset'] = 'external'
    x['mode'] = 'static'
    x['binder_seq'] = x['binder_sequence']
    x['target_seq'] = x['target_sequence']
    x['cif'] = x['cif_path']
    x['pae'] = x['pae_path']
    x['pae_format'] = 'npz'
    x['uid'] = 'ext|' + x['pool'].astype(str) + '|' + x['job_id'].astype(str) + '|static'
    x['in_std1043'] = False
    ls = x['label_status'].astype(str).str.lower()
    x['label'] = np.where(ls == 'positive', 1.0, np.where(ls == 'negative', 0.0, np.nan))
    kd = pd.to_numeric(x['KD_nM'], errors='coerce')
    x['kd_nM'] = kd
    x['KD_nM_raw'] = kd
    x['label_high100'] = np.where(x['label'] == 1.0, np.where(kd < 100, 1.0, 0.0),
                                  np.where(x['label'] == 0.0, 0.0, np.nan))
    x['label_10nM'] = np.where(x['label'] == 1.0, np.where(kd < 10, 1.0, 0.0),
                               np.where(x['label'] == 0.0, 0.0, np.nan))
    x['sc50_ci_lb_nM'] = np.nan
    x['sc50_ci_ub_nM'] = np.nan
    x['group_id'] = x['cohort'] + '|' + x['target'].astype(str) + '|' + x['job_id'].astype(str)
    x['label_an_10nM'] = np.nan
    x['label_cao_sc50_10nM'] = np.nan
    x['label_cao_sc50_high100'] = np.nan
    x['design_id'] = x['design_id'].astype(str)
    x['job_id'] = x['job_id'].astype(str)
    x['score_direction'] = np.where(x['pool'] == 'bindinggym_bh3', 'higher_is_better', '')
    return x


def main():
    d = build_dev()
    e = build_external()
    keep = ['uid', 'subset', 'pool', 'cohort', 'mode', 'design_id', 'job_id', 'target', 'dataset_key',
            'binder_seq', 'target_seq', 'cif', 'pae', 'pae_format', 'plddt_path', 'confidence_path',
            'label', 'label_binder', 'label_high100', 'label_10nM', 'label_an_10nM', 'label_cao_sc50_10nM',
            'label_cao_sc50_high100', 'label_status', 'kd_nM', 'KD_nM_raw', 'log10_KD_nM',
            'sc50_ci_lb_nM', 'sc50_ci_ub_nM', 'in_std1043', 'score', 'score_name', 'score_direction',
            'group_id', 'tseq_hash']
    dd = d.reindex(columns=keep)
    ee = e.reindex(columns=keep)
    allm = pd.concat([dd, ee], ignore_index=True)
    allm['plddt_path'] = allm['plddt_path'].replace({np.nan: None})
    # pandas stores NaN; convert to None/'' so parse_complex sees missing plddt
    allm['plddt_path'] = allm['plddt_path'].apply(lambda v: None if (isinstance(v, float) and np.isnan(v)) or str(v) in ('nan', 'None', '') else str(v))
    allm['confidence_path'] = allm['confidence_path'].apply(lambda v: None if (isinstance(v, float) and np.isnan(v)) or str(v) in ('nan', 'None', '') else str(v))
    allm['pae_format'] = allm['pae_format'].fillna('json')
    allm.to_csv(OUT / 'baselines_manifest.csv', index=False)
    print('wrote', OUT / 'baselines_manifest.csv', allm.shape)
    print(allm.groupby(['subset', 'mode']).size().to_string())
    print('\nper cohort/mode:')
    print(allm.groupby(['subset', 'mode', 'cohort']).size().to_string())
    print('\nconfidence coverage (static):')
    s = allm[allm['mode'] == 'static']
    print(s.groupby('cohort').agg(n=('uid', 'size'), conf=('confidence_path', lambda x: x.notna().sum()),
                                  kd=('kd_nM', lambda x: x.notna().sum()),
                                  label=('label', lambda x: x.notna().sum())).to_string())


if __name__ == '__main__':
    main()
