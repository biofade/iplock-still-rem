"""Evaluate frozen exact STILL-Head: dev blocks, external binary, BindingGYM DMS, external KD.

Hit/EF metrics use the v2 baseline "score-tie aware expected" convention, exactly
matching frozen_baselines/code/evaluate_baselines.py::_tie_aware_hits.
"""
import json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

WORK = Path(r'D:\dsh\work\still_v7')
OUT = Path(r'D:\dsh\downloads\STILL_HEAD_EXACT')
BASB = Path(r'D:\dsh\downloads\frozen_baselines')
DEV = ['AN', 'PB', 'CAO', 'WATSON', 'BENNETT']
EXT_BIN = ['ABG', 'BENCHBENCH', 'EGFR_R2', 'PDBENCH', 'SCORPION']
BASELINES = ['ipSAE_min', 'ipSAE_max', 'neg_min_pAE', 'neg_pAE_interaction', 'ipTM',
             'ranking_confidence', 'pDockQ2', 'pDockQ', 'interface_pLDDT',
             'binder_pLDDT', 'dSASA', 'interface_contacts_8A', 'interface_hbonds',
             'neg_clash_count']


def tie_aware_hits(y, s, maxk=15):
    """Expected hits@k under random tie-breaking (copy of v2 baseline rule)."""
    y = np.asarray(y, float); s = np.asarray(s, float)
    n = len(y)
    hits = np.zeros(maxk, float)
    if n == 0:
        return hits
    order = np.argsort(-s, kind='mergesort')
    ss = s[order]; ys = y[order]
    groups = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and ss[j] == ss[i]:
            j += 1
        groups.append((i, j, float(ys[i:j].sum())))
        i = j
    for k in range(1, maxk + 1):
        rem = min(k, n)
        tot = 0.0
        for i, j, p in groups:
            if rem <= i:
                break
            take = min(j - i, rem - i)
            tot += p * take / (j - i)
            if rem <= j:
                break
        hits[k - 1] = tot
    return hits


def target_metrics(y, s):
    y = np.asarray(y, float); s = np.asarray(s, float)
    ok = np.isfinite(y) & np.isfinite(s)
    y = y[ok]; s = s[ok]
    n = len(y); npos = float(y.sum())
    out = dict(n=n, npos=npos, AUPRC=np.nan, AUROC=np.nan,
               Hits1=np.nan, Hits5=np.nan, Hits10=np.nan,
               EF1=np.nan, EF5=np.nan, EF10=np.nan, EFMax=np.nan)
    if n == 0:
        return out
    if 0 < npos < n:
        out['AUPRC'] = float(average_precision_score(y, s))
        out['AUROC'] = float(roc_auc_score(y, s))
    h = tie_aware_hits(y, s, 15)
    prev = npos / n
    for k in [1, 5, 10]:
        out[f'Hits{k}'] = float(h[k - 1])
        out[f'EF{k}'] = (h[k - 1] / min(k, n)) / prev if npos > 0 else np.nan
    if npos > 0:
        keff = int(min(15, max(1, npos)))
        out['EFMax'] = (h[keff - 1] / min(keff, n)) / prev
    return out


def aggregate(rows):
    x = pd.DataFrame(rows)
    if len(x) == 0:
        return dict(n_targets=0, n_mixed=0, AUPRC=np.nan, AUROC=np.nan,
                    Hits1=np.nan, EF1=np.nan, Hits5=np.nan, EF5=np.nan,
                    Hits10=np.nan, EF10=np.nan, EFMax=np.nan)
    mix = x[(x.npos > 0) & (x.npos < x.n)]
    pos = x[x.npos > 0]
    o = dict(n_targets=int(len(x)), n_mixed=int(len(mix)))
    o['AUPRC'] = float(mix.AUPRC.mean()) if len(mix) else np.nan
    o['AUROC'] = float(mix.AUROC.mean()) if len(mix) else np.nan
    for k in [1, 5, 10]:
        o[f'Hits{k}'] = float(pos[f'Hits{k}'].sum()) if len(pos) else np.nan
        o[f'EF{k}'] = float(pos[f'EF{k}'].mean()) if len(pos) else np.nan
    o['EFMax'] = float(pos['EFMax'].mean()) if len(pos) else np.nan
    return o


def eval_block(df, label_col, score_col, cohorts=None, mode=None, std1043=False):
    d = df
    if cohorts is not None:
        d = d[d['cohort'].isin(cohorts)]
    if mode is not None:
        d = d[d['mode'] == mode]
    if std1043:
        d = d[d['in_std1043'] == True]
    d = d[d[label_col].notna()]
    rows = []
    for (cohort, target), g in d.groupby(['cohort', 'target'], sort=False):
        m = target_metrics(g[label_col].to_numpy(float), g[score_col].to_numpy(float))
        m.update(cohort=cohort, target=target, method=score_col)
        rows.append(m)
    return rows


def robust4a(dev, score_col):
    st = dev[(dev['mode'] == 'static') & dev['cohort'].isin(DEV)].set_index(['cohort', 'design_id'])
    fo = dev[dev['mode'] == '4a'].set_index(['cohort', 'design_id'])
    common = st.index.intersection(fo.index)
    sub = st.loc[common].reset_index()
    vals = []
    for (co, t), g in sub.groupby(['cohort', 'target']):
        idx = pd.MultiIndex.from_arrays([g['cohort'], g['design_id']])
        f4 = fo.loc[idx]
        a = g[score_col].to_numpy(float)
        b = f4[score_col].to_numpy(float)
        rho = float(spearmanr(a, b).correlation) if len(a) >= 3 and np.std(a) > 0 and np.std(b) > 0 else np.nan
        vals.append(rho)
    return float(pd.Series(vals).mean())


def add_rank(table, metric):
    """Higher-better rank of STILL_Head among STILL_Head + 14 baselines."""
    t = table.copy()
    t['_rank'] = t[metric].rank(ascending=False, method='min')
    return t


def main():
    dev = pd.read_csv(OUT / 'exact_head_dev_scores.csv', low_memory=False)
    ext = pd.read_csv(OUT / 'exact_head_external_scores.csv', low_memory=False)
    eb = pd.read_csv(BASB / 'scores' / 'external_5820_baselines.csv', low_memory=False)
    man = pd.read_csv(BASB / 'meta' / 'baselines_manifest.csv', low_memory=False)
    print('dev', dev.shape, 'external', ext.shape, 'baseline', eb.shape, 'manifest', man.shape, flush=True)

    # ---- dev blocks (tie-aware) ----
    dev_rows = []
    dev_pt_rows = []
    for key, mode, cohs, lab, std in [
        ('static_ALL5', 'static', DEV, 'label', False),
        ('4A_ALL5', '4a', DEV, 'label', False),
        ('Cao100', 'static', ['CAO'], 'label_high100', False),
        ('std1043', 'static', DEV, 'label', True),
        ('ABG_binary', 'static', ['ABG'], 'label', False),
        ('ABG_high100', 'static', ['ABG'], 'label_high100', False),
    ]:
        rows = eval_block(dev, lab, 'S_head', cohs, mode, std)
        m = aggregate(rows)
        dev_rows.append(dict(block=key, **m))
        for r in rows:
            dev_pt_rows.append(dict(block=key, **r))
        dev_rows[-1]['_per_target'] = None
    D = pd.DataFrame([{k: v for k, v in r.items() if k != '_per_target'} for r in dev_rows])
    D.to_csv(OUT / 'exact_head_dev_metrics.csv', index=False)
    pd.DataFrame(dev_pt_rows).to_csv(OUT / 'exact_head_dev_per_target.csv', index=False)
    dev_spear = robust4a(dev, 'S_head')

    # ---- external binary ----
    e = eb.copy()
    e = e.merge(ext[['uid', 'S_head']].rename(columns={'S_head': 'STILL_Head'}), on='uid', how='left')
    assert e['STILL_Head'].notna().all(), (e['STILL_Head'].isna().sum(), 'external STILL_Head missing')
    e['seen_target'] = e['target'].astype(str).isin(set(dev['target'].astype(str)))
    e['seen_design'] = e['design_id'].astype(str).isin(set(dev['design_id'].astype(str)))
    methods = ['STILL_Head'] + BASELINES
    subsets = [('ABG', ['ABG']), ('BENCHBENCH', ['BENCHBENCH']), ('EGFR_R2', ['EGFR_R2']),
               ('PDBENCH', ['PDBENCH']), ('SCORPION', ['SCORPION']), ('ALL_EXTERNAL', EXT_BIN),
               ('NON_ABG_BINARY', ['BENCHBENCH', 'EGFR_R2', 'PDBENCH', 'SCORPION'])]
    ext_rows = []; per_target_rows = []
    for name, cohs in subsets:
        sub = e[e['cohort'].isin(cohs)]
        for meth in methods:
            if meth not in sub.columns:
                continue
            d = sub[sub['label'].notna()]
            if len(d) == 0:
                continue
            rows = eval_block(d, 'label', meth, cohorts=None, mode=None)
            m = aggregate(rows)
            ext_rows.append(dict(cohort=name, method=meth, n_designs=int(len(d)), **m))
            for r in rows:
                r2 = dict(r); r2['cohort'] = name
                per_target_rows.append(r2)
    # strict target-unseen subset
    sub = e[e['label'].notna() & ~e['seen_target']]
    for meth in methods:
        if meth not in sub.columns:
            continue
        rows = eval_block(sub, 'label', meth, cohorts=None, mode=None)
        m = aggregate(rows)
        ext_rows.append(dict(cohort='UNSEEN_TARGET_BINARY', method=meth, n_designs=int(len(sub)), **m))
        for r in rows:
            r2 = dict(r); r2['cohort'] = 'UNSEEN_TARGET_BINARY'
            per_target_rows.append(r2)
    E = pd.DataFrame(ext_rows)
    E.to_csv(OUT / 'exact_head_external_binary.csv', index=False)
    PT = pd.DataFrame(per_target_rows)
    PT.to_csv(OUT / 'exact_head_external_per_target.csv', index=False)

    # ABG label_high100 (a second binary endpoint; ABG is seen)
    abg_hi_rows = []
    sub = e[e['cohort'] == 'ABG']
    for meth in methods:
        if meth not in sub.columns:
            continue
        d = sub[sub['label_high100'].notna()]
        rows = eval_block(d, 'label_high100', meth, cohorts=None, mode=None)
        m = aggregate(rows)
        abg_hi_rows.append(dict(cohort='ABG_HIGH100', method=meth, n_designs=int(len(d)), **m))
    ABG_HI = pd.DataFrame(abg_hi_rows)
    ABG_HI.to_csv(OUT / 'exact_head_external_abg_high100.csv', index=False)

    # ---- BindingGYM DMS ----
    bg = e[e['cohort'] == 'BINDINGGYM'].copy()
    dms_rows = []
    for meth in methods:
        if meth not in bg.columns:
            continue
        valid = bg.dropna(subset=[meth, 'score'])
        if len(valid) >= 3:
            sp = spearmanr(valid[meth], valid['score']).correlation
            dms_rows.append(dict(scope='pooled', method=meth, n=int(len(valid)),
                                 spearman=float(sp), target='POOLED'))
        for (coh, t), g in bg.groupby(['cohort', 'target']):
            g2 = g.dropna(subset=[meth, 'score'])
            if len(g2) >= 3:
                sp2 = spearmanr(g2[meth], g2['score']).correlation
                dms_rows.append(dict(scope='target', method=meth, n=int(len(g2)),
                                     spearman=float(sp2), target=str(t)))
    DMS = pd.DataFrame(dms_rows)
    # top-10% per-target AUPRC
    top_rows = []
    for meth in methods:
        if meth not in bg.columns:
            continue
        vals = []
        for (coh, t), g in bg.groupby(['cohort', 'target']):
            g = g.dropna(subset=[meth, 'score'])
            if len(g) < 5:
                continue
            k = max(1, int(math.ceil(0.10 * len(g))))
            order = np.argsort(-g['score'].to_numpy(float), kind='stable')
            y = np.zeros(len(g)); y[order[:k]] = 1
            if 0 < y.sum() < len(y):
                vals.append(float(average_precision_score(y, g[meth].to_numpy(float))))
        top_rows.append(dict(method=meth, scope='top10pct_AUPRC',
                             n_targets=len(vals), top10_AUPRC=float(np.mean(vals)) if vals else np.nan))
    TOP = pd.DataFrame(top_rows)
    DMS.to_csv(OUT / 'exact_head_bindinggym_dms.csv', index=False)
    TOP.to_csv(OUT / 'exact_head_bindinggym_top10.csv', index=False)

    # ---- external quantitative KD endpoints (mirror v2 baseline section 5.2) ----
    q = e.merge(man[['uid', 'kd_nM', 'sc50_ci_ub_nM']], on='uid', how='left', suffixes=('', '_man'))
    if 'kd_nM_man' in q.columns:
        q['kd_nM'] = q['kd_nM_man']
    for coh, only_pos in [('ABG', True), ('BENCHBENCH', True), ('EGFR_R2', True), ('SCORPION', False)]:
        d = q[q['cohort'] == coh].copy()
        kd = pd.to_numeric(d['kd_nM'], errors='coerce').to_numpy(float)
        d['_aff'] = np.where(kd > 0, -np.log10(kd), np.nan)
        if only_pos:
            d = d[d['_aff'].notna()]
        for meth in methods:
            if meth not in d.columns:
                continue
            a = pd.to_numeric(d[meth], errors='coerce').to_numpy(float)
            y = d['_aff'].to_numpy(float)
            ok = np.isfinite(a) & np.isfinite(y)
            n = int(ok.sum())
            sp = (float(spearmanr(a[ok], y[ok]).correlation)
                  if n >= 3 and np.std(a[ok]) > 1e-12 and np.std(y[ok]) > 1e-12 else np.nan)
            dms_rows.append(dict(scope='kd_pooled', method=meth, n=n, spearman=sp, target=coh))
    KDOUT = pd.DataFrame([r for r in dms_rows if r['scope'] == 'kd_pooled'])
    KDOUT.to_csv(OUT / 'exact_head_external_kd_spearman.csv', index=False)

    # ---- summary ----
    all_ext = E[(E['cohort'] == 'ALL_EXTERNAL')]
    non_abg = E[E['cohort'] == 'NON_ABG_BINARY']
    unseen = E[E['cohort'] == 'UNSEEN_TARGET_BINARY']
    n_nonabg = int((e['cohort'] != 'ABG').sum())
    n_unseen_t = int((~e['seen_target']).sum())
    n_unseen_d = int((~e['seen_design']).sum())
    summary = dict(
        model='STILL-Head (STILL_Head_v6P1) exact form',
        priors=json.loads((OUT / 'exact_head_priors.json').read_text(encoding='utf-8')),
        n_dev=int(len(dev)), n_external=int(len(ext)),
        dev_static_ALL5=D[D.block == 'static_ALL5'].iloc[0].to_dict(),
        dev_4A_ALL5=D[D.block == '4A_ALL5'].iloc[0].to_dict(),
        dev_Cao100=D[D.block == 'Cao100'].iloc[0].to_dict(),
        dev_std1043=D[D.block == 'std1043'].iloc[0].to_dict(),
        dev_ABG_binary=D[D.block == 'ABG_binary'].iloc[0].to_dict(),
        dev_ABG_high100=D[D.block == 'ABG_high100'].iloc[0].to_dict(),
        dev_4A_spearman=dev_spear,
        n_external_binary_labeled=int((e['label'].notna() & e['cohort'].isin(EXT_BIN)).sum()),
        n_external_scored=int(e['STILL_Head'].notna().sum()),
        n_external_no_binary_label=int((e['label'].isna()).sum()),
        n_external_dms=int((e['cohort'] == 'BINDINGGYM').sum()),
        n_abg=int((e['cohort'] == 'ABG').sum()),
        n_abg_labeled=int(((e['cohort'] == 'ABG') & e['label'].notna()).sum()),
        n_same_design_as_dev=int(e['seen_design'].sum()),
        n_same_target_as_dev=int(e['seen_target'].sum()),
        n_non_abg=n_nonabg, n_target_unseen=n_unseen_t, n_design_unseen=n_unseen_d,
        n_non_abg_binary_labeled=int(((e['cohort'] != 'ABG') & e['label'].notna()).sum()),
        n_design_unseen_binary_labeled=int((~e['seen_design'] & e['label'].notna()).sum()),
        n_target_unseen_binary_labeled=int((~e['seen_target'] & e['label'].notna()).sum()),
        n_abg_high100_labeled=int(((e['cohort'] == 'ABG') & e['label_high100'].notna()).sum()),
        ALL_EXTERNAL_STILLHead=all_ext[all_ext.method == 'STILL_Head'].iloc[0].to_dict(),
        NON_ABG_STILLHead=non_abg[non_abg.method == 'STILL_Head'].iloc[0].to_dict(),
        UNSEEN_TARGET_STILLHead=unseen[unseen.method == 'STILL_Head'].iloc[0].to_dict(),
        BindingGYM_STILLHead_pooled=DMS[(DMS.scope == 'pooled') & (DMS.method == 'STILL_Head')].iloc[0].to_dict(),
        BindingGYM_STILLHead_top10=TOP[TOP.method == 'STILL_Head'].iloc[0].to_dict(),
        ABG_HIGH100_STILLHead=ABG_HI[ABG_HI.method == 'STILL_Head'].iloc[0].to_dict(),
    )
    (OUT / 'exact_head_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, (dict, list))}, indent=2), flush=True)
    print('\nDEV\n', D.to_string(index=False), flush=True)
    print('\nALL_EXTERNAL (sorted AUPRC)\n',
          all_ext.sort_values('AUPRC', ascending=False).to_string(index=False), flush=True)
    print('\nNON_ABG\n', non_abg.sort_values('AUPRC', ascending=False).to_string(index=False), flush=True)
    print('\nUNSEEN_TARGET\n', unseen.sort_values('AUPRC', ascending=False).to_string(index=False), flush=True)
    print('\nDMS pooled\n', DMS[DMS.scope == 'pooled'].sort_values('spearman', ascending=False).to_string(index=False), flush=True)
    print('\nKD\n', KDOUT.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
