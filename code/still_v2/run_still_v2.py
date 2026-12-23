"""Evaluate the candidate STILL v2 (two-axis thermodynamic additive model) on dev and external 5,820.

Formula (user definition):
    STILL_v2 = 0.75*Z0 + 0.25*(z_A + z_B)/2 - 0.5*tanh(n_bb/2)
using the existing exact STILL-Head score tables; no feature is recomputed and no parameter refit.
"""
import json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

WORK = Path(r'D:\dsh\work\still_v7')
EXACT = Path(r'D:\dsh\downloads\STILL_HEAD_EXACT')
BASE = Path(r'D:\dsh\downloads\frozen_baselines')
OUT = Path(r'D:\dsh\downloads\STILL_V2')
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(WORK))
from evaluate_exact_head_frozen import eval_block, aggregate

DEV = ['AN', 'PB', 'CAO', 'WATSON', 'BENNETT']
EXT_BIN = ['ABG', 'BENCHBENCH', 'EGFR_R2', 'PDBENCH', 'SCORPION']
BASELINES = ['ipSAE_min', 'ipSAE_max', 'neg_min_pAE', 'neg_pAE_interaction', 'ipTM',
             'ranking_confidence', 'pDockQ2', 'pDockQ', 'interface_pLDDT', 'binder_pLDDT',
             'dSASA', 'interface_contacts_8A', 'interface_hbonds', 'neg_clash_count']
METHODS = ['STILL_v2', 'Psi0', 'STILL_Head'] + BASELINES
PSI0 = 0.15045156641053167


def add_v2(df):
    df = df.copy()
    df['STILL_v2'] = (0.75 * df['Z0'] + 0.25 * 0.5 * (df['z_A'] + df['z_B'])
                      - 0.5 * np.tanh(df['n_bb'] / 2.0))
    if 'STILL_Head' not in df.columns and 'S_head' in df.columns:
        df['STILL_Head'] = df['S_head']
    return df


def robust4a(st, fo, score):
    st = st.set_index(['cohort', 'design_id'])
    fo = fo.set_index(['cohort', 'design_id'])
    common = st.index.intersection(fo.index)
    sub = st.loc[common].reset_index()
    vals = []
    for (co, t), g in sub.groupby(['cohort', 'target']):
        idx = pd.MultiIndex.from_arrays([g['cohort'], g['design_id']])
        f4 = fo.loc[idx]
        a = g[score].to_numpy(float); b = f4[score].to_numpy(float)
        rho = float(spearmanr(a, b).correlation) if len(a) >= 3 and np.std(a) > 0 and np.std(b) > 0 else np.nan
        vals.append(rho)
    return float(pd.Series(vals).mean())


def add_ranks(df, methods_rank):
    out = []
    for coh, g in df.groupby('cohort', sort=False):
        g = g.copy()
        row = dict(cohort=coh,
                   n_designs=int(g['n_designs'].iloc[0]) if 'n_designs' in g.columns else None,
                   n_targets=int(g['n_targets'].iloc[0]), n_mixed=int(g['n_mixed'].iloc[0]))
        for m in ['AUPRC', 'AUROC', 'Hits1', 'Hits5', 'Hits10', 'EF1', 'EF5', 'EF10']:
            g['_r'] = g[m].rank(ascending=False, method='average')
            row[m] = float(g.loc[g['method'] == 'STILL_v2', m].iloc[0])
            row['rank_' + m] = float(g.loc[g['method'] == 'STILL_v2', '_r'].iloc[0])
        gb = g[g['method'] != 'STILL_v2']
        # best baseline by AUPRC and AUROC
        best_ap = gb.sort_values(['AUPRC', 'AUROC'], ascending=False).iloc[0]
        best_au = gb.sort_values(['AUROC', 'AUPRC'], ascending=False).iloc[0]
        row['best_baseline_AUPRC'] = best_ap['method']; row['best_baseline_AUPRC_value'] = float(best_ap['AUPRC'])
        row['best_baseline_AUROC'] = best_au['method']; row['best_baseline_AUROC_value'] = float(best_au['AUROC'])
        out.append(row)
    return pd.DataFrame(out)


def main():
    xdev = add_v2(pd.read_csv(EXACT / 'exact_head_dev_scores.csv', low_memory=False))
    xext = add_v2(pd.read_csv(EXACT / 'exact_head_external_scores.csv', low_memory=False))
    bstat = pd.read_csv(BASE / 'scores' / 'dev_static_baselines.csv', low_memory=False)
    b4 = pd.read_csv(BASE / 'scores' / 'dev_4a_baselines.csv', low_memory=False)
    eb = pd.read_csv(BASE / 'scores' / 'external_5820_baselines.csv', low_memory=False)
    man = pd.read_csv(BASE / 'meta' / 'baselines_manifest.csv', low_memory=False)

    # Save compact score tables (all key columns)
    keep = ['uid', 'subset', 'mode', 'cohort', 'design_id', 'target', 'label', 'label_high100',
            'P1_trap_v6', 'x4', 'S_bt', 'S_tb', 'n_bb', 'E_hot_depth', 'S_harm', 'S_hot', 'S_spec',
            'Psi0', 'P3_smooth', 'M6_elec_comp', 'z_A', 'z_B', 'Z0', 'Zphys',
            'S_head', 'STILL_Head', 'STILL_v2']
    xdev[[c for c in keep if c in xdev.columns]].to_csv(OUT / 'still_v2_dev_scores.csv', index=False)
    xext[[c for c in keep if c in xext.columns]].to_csv(OUT / 'still_v2_external_scores.csv', index=False)

    # dev merges: 5-cohort static and 4A baseline files already exclude ABG
    st = bstat.merge(xdev[['uid', 'STILL_v2', 'S_head', 'STILL_Head', 'Psi0']], on='uid', how='left')
    f4 = b4.merge(xdev[['uid', 'STILL_v2', 'S_head', 'STILL_Head', 'Psi0']], on='uid', how='left')
    assert st['STILL_v2'].notna().all() and f4['STILL_v2'].notna().all()

    dev_blocks = [
        ('static_ALL5', st, 'label', 'static', False),
        ('4A_ALL5', f4, 'label', '4a', False),
        ('Cao100', st, 'label_high100', 'static', False),
        ('std1043', st, 'label', 'static', True),
    ]
    rows = []
    for bname, frame, lab, mode, std in dev_blocks:
        for meth in METHODS:
            m = aggregate(eval_block(frame, lab, meth, cohorts=DEV, mode=mode, std1043=std))
            rows.append(dict(region='dev', block=bname, cohort=bname, method=meth, **m))

    # external merge
    e = eb.merge(xext[['uid', 'STILL_v2', 'S_head', 'STILL_Head', 'Psi0']], on='uid', how='left')
    assert e['STILL_v2'].notna().all()
    e['seen_target'] = e['target'].astype(str).isin(set(xdev['target'].astype(str)))

    ext_subsets = [('ABG', ['ABG']), ('BENCHBENCH', ['BENCHBENCH']), ('EGFR_R2', ['EGFR_R2']),
                   ('PDBENCH', ['PDBENCH']), ('SCORPION', ['SCORPION']),
                   ('ALL_EXTERNAL', EXT_BIN),
                   ('NON_ABG_BINARY', ['BENCHBENCH', 'EGFR_R2', 'PDBENCH', 'SCORPION'])]
    for name, cohs in ext_subsets:
        sub = e[e['cohort'].isin(cohs) & e['label'].notna()]
        for meth in METHODS:
            m = aggregate(eval_block(sub, 'label', meth, cohorts=None, mode=None))
            rows.append(dict(region='external', block=name, cohort=name, method=meth, **m))
    sub = e[e['label'].notna() & ~e['seen_target']]
    for meth in METHODS:
        m = aggregate(eval_block(sub, 'label', meth, cohorts=None, mode=None))
        rows.append(dict(region='external', block='UNSEEN_TARGET_BINARY',
                         cohort='UNSEEN_TARGET_BINARY', method=meth, **m))
    # ABG high100 (seen)
    sub = e[e['cohort'] == 'ABG']
    for meth in METHODS:
        d = sub[sub['label_high100'].notna()]
        m = aggregate(eval_block(d, 'label_high100', meth, cohorts=None, mode=None))
        rows.append(dict(region='external', block='ABG_HIGH100', cohort='ABG_HIGH100', method=meth, **m))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / 'still_v2_all_metrics_long.csv', index=False)

    # external ranking table (STILL v2 + 14 baselines; Psi0/STILL-Head excluded from rank)
    rank_src = T[T.region == 'external'].copy()
    rank_src = rank_src[rank_src['method'].isin(['STILL_v2'] + BASELINES)]
    rank_tables = []
    for coh in ['ABG', 'BENCHBENCH', 'EGFR_R2', 'PDBENCH', 'SCORPION', 'ALL_EXTERNAL',
                'NON_ABG_BINARY', 'UNSEEN_TARGET_BINARY', 'ABG_HIGH100']:
        g = rank_src[rank_src.cohort == coh].copy()
        rank_tables.append(add_ranks(g, ['STILL_v2'] + BASELINES))
    R = pd.concat(rank_tables, ignore_index=True)
    R.to_csv(OUT / 'still_v2_external_ranks.csv', index=False)

    # dev ranking table (STILL v2 + 14 baselines; Psi0/STILL-Head excluded)
    rank_dev_src = T[T.region == 'dev'].copy()
    rank_dev_src = rank_dev_src[rank_dev_src['method'].isin(['STILL_v2'] + BASELINES)]
    rd = []
    for blk in ['static_ALL5', '4A_ALL5', 'Cao100', 'std1043']:
        g = rank_dev_src[rank_dev_src.block == blk].copy()
        g['cohort'] = blk
        rd.append(add_ranks(g, ['STILL_v2'] + BASELINES))
    RD = pd.concat(rd, ignore_index=True)
    RD.to_csv(OUT / 'still_v2_dev_ranks.csv', index=False)

    # 4A Spearman for all methods
    sp_rows = []
    for meth in METHODS:
        if meth in xdev.columns:
            s = robust4a(xdev[xdev['mode'] == 'static'], xdev[xdev['mode'] == '4a'], meth)
        elif meth in bstat.columns and meth in b4.columns:
            s = robust4a(bstat, b4, meth)
        else:
            s = np.nan
        sp_rows.append(dict(method=meth, spearman_4a=s))
    SP = pd.DataFrame(sp_rows)
    SP.to_csv(OUT / 'still_v2_dev_4a_spearman.csv', index=False)

    # BindingGYM DMS
    bg = e[e['cohort'] == 'BINDINGGYM'].copy()
    dmsrows = []
    for meth in METHODS:
        if meth not in bg.columns:
            continue
        valid = bg.dropna(subset=[meth, 'score'])
        if len(valid) >= 3:
            dmsrows.append(dict(scope='pooled', target='POOLED', method=meth, n=int(len(valid)),
                                spearman=float(spearmanr(valid[meth], valid['score']).correlation)))
        for t, g in bg.groupby('target'):
            g = g.dropna(subset=[meth, 'score'])
            if len(g) >= 3:
                dmsrows.append(dict(scope='target', target=str(t), method=meth, n=int(len(g)),
                                    spearman=float(spearmanr(g[meth], g['score']).correlation)))
        vals = []
        for t, g in bg.groupby('target'):
            g = g.dropna(subset=[meth, 'score'])
            if len(g) < 5:
                continue
            k = max(1, int(math.ceil(0.10 * len(g))))
            order = np.argsort(-g['score'].to_numpy(float), kind='stable')
            y = np.zeros(len(g)); y[order[:k]] = 1
            if 0 < y.sum() < len(y):
                vals.append(float(average_precision_score(y, g[meth].to_numpy(float))))
        dmsrows.append(dict(scope='top10_AUPRC', target='BINDINGGYM', method=meth,
                            n=len(vals), spearman=float(np.mean(vals)) if vals else np.nan))
    DMS = pd.DataFrame(dmsrows)
    DMS.to_csv(OUT / 'still_v2_bindinggym_dms.csv', index=False)

    # KD endpoints
    q = e.merge(man[['uid', 'kd_nM']], on='uid', how='left')
    kdrows = []
    for coh, only_pos in [('ABG', True), ('BENCHBENCH', True), ('EGFR_R2', True), ('SCORPION', False)]:
        d = q[q['cohort'] == coh].copy()
        kd = pd.to_numeric(d['kd_nM'], errors='coerce').to_numpy(float)
        d['_aff'] = np.where(kd > 0, -np.log10(kd), np.nan)
        if only_pos:
            d = d[d['_aff'].notna()]
        for meth in METHODS:
            a = pd.to_numeric(d[meth], errors='coerce').to_numpy(float)
            y = d['_aff'].to_numpy(float)
            ok = np.isfinite(a) & np.isfinite(y)
            n = int(ok.sum())
            sp = (float(spearmanr(a[ok], y[ok]).correlation)
                  if n >= 3 and np.std(a[ok]) > 1e-12 and np.std(y[ok]) > 1e-12 else np.nan)
            kdrows.append(dict(cohort=coh, method=meth, n=n, spearman=sp))
    KD = pd.DataFrame(kdrows)
    KD.to_csv(OUT / 'still_v2_external_kd_spearman.csv', index=False)

    # summary
    def get(blk, meth):
        return T[(T.region == 'external') & (T.block == blk) & (T.method == meth)].iloc[0].to_dict()
    def getd(blk, meth):
        return T[(T.region == 'dev') & (T.block == blk) & (T.method == meth)].iloc[0].to_dict()
    summary = dict(
        model='STILL v2 (two-axis thermodynamic additive; candidate run)',
        formula='0.75*Z0 + 0.25*(z_A+z_B)/2 - 0.5*tanh(n_bb/2)',
        n_dev_scores=int(len(xdev)), n_external_scores=int(len(xext)),
        dev_static=getd('static_ALL5', 'STILL_v2'),
        dev_4a=getd('4A_ALL5', 'STILL_v2'),
        ext_ALL=get('ALL_EXTERNAL', 'STILL_v2'),
        ext_NON_ABG=get('NON_ABG_BINARY', 'STILL_v2'),
        ext_UNSEEN=get('UNSEEN_TARGET_BINARY', 'STILL_v2'),
        ext_ABG=get('ABG', 'STILL_v2'),
        ext_ABG_HIGH100=get('ABG_HIGH100', 'STILL_v2'),
        dms_pooled=float(DMS[(DMS.scope == 'pooled') & (DMS.method == 'STILL_v2')].iloc[0].spearman),
        dms_top10=float(DMS[(DMS.scope == 'top10_AUPRC') & (DMS.method == 'STILL_v2')].iloc[0].spearman),
        n_bb_positive_external=int((xext['n_bb'] > 0).sum()),
    )
    (OUT / 'still_v2_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)
    print('\nALL external\n', T[(T.region == 'external') & (T.block == 'ALL_EXTERNAL')]
          .sort_values('AUPRC', ascending=False).to_string(index=False), flush=True)
    print('\nUNSEEN\n', T[(T.region == 'external') & (T.block == 'UNSEEN_TARGET_BINARY')]
          .sort_values('AUPRC', ascending=False).to_string(index=False), flush=True)
    print('\nDMS\n', DMS.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
