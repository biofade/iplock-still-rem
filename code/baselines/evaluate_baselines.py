"""Evaluate the frozen 14-baseline score tables with the plan's exact metric conventions."""
from __future__ import annotations
import math, json, sys, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr, kendalltau
from sklearn.metrics import average_precision_score, roc_auc_score

_TOOL_DIR = Path(__file__).resolve().parent
BASE = Path(os.environ.get('BASELINES_V2_BASE', str(_TOOL_DIR.parent)))
RES = BASE / 'results'
OUT = BASE / 'metrics'
OUT.mkdir(parents=True, exist_ok=True)
KS = [1, 2, 3, 5, 10, 15]
DEV_COHORTS = ['AN', 'PB', 'CAO', 'WATSON', 'BENNETT']
# CONF3 is the confidence-covered dev subset (AN/PB have no confidence JSON);
# it exists so ipTM / ranking_confidence can be compared with full-coverage
# baselines on exactly the same rows.
DEV_SETS = {'ALL5': DEV_COHORTS, 'nonCao': ['AN', 'PB', 'WATSON', 'BENNETT'], 'PB+AN': ['PB', 'AN'],
            'Cao': ['CAO'], 'CONF3': ['CAO', 'WATSON', 'BENNETT']}
EXT_COHORTS = ['ABG', 'BENCHBENCH', 'EGFR_R2', 'PDBENCH', 'SCORPION']
BASE_SCORES = ['ipTM', 'ranking_confidence', 'neg_pAE_interaction', 'neg_min_pAE', 'interface_pLDDT',
               'binder_pLDDT', 'ipSAE_min', 'ipSAE_max', 'pDockQ', 'pDockQ2', 'dSASA',
               'interface_contacts_8A', 'interface_hbonds', 'neg_clash_count']
EXTRA_SCORES = ['confidence_score']


def b(v):
    if v is None:
        return False
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    return str(v).strip().lower() in ('true', '1', '1.0')


def load_all():
    man = pd.read_csv(BASE / 'baselines_manifest.csv', low_memory=False)
    parts = []
    for fname, score_set in [('dev_static_baselines.csv', 'dev_static'), ('dev_4a_baselines.csv', 'dev_4a'),
                             ('external_5820_baselines.csv', 'external')]:
        p = RES / fname
        if not p.exists():
            continue
        d = pd.read_csv(p, low_memory=False)
        d['_scoreset'] = score_set
        parts.append(d)
    if not parts:
        raise SystemExit('no baseline score files')
    F = pd.concat(parts, ignore_index=True)
    if 'in_std1043' in F:
        F['in_std1043'] = F['in_std1043'].map(b)
    # bring kd/sc50/score from the manifest
    extra = man[['uid', 'kd_nM', 'sc50_ci_ub_nM', 'score']].copy()
    extra = extra.rename(columns={'score': 'dms_score'})
    F = F.drop(columns=[c for c in ['kd_nM', 'sc50_ci_ub_nM', 'score'] if c in F.columns])
    F = F.merge(extra, on='uid', how='left')
    kd = pd.to_numeric(F['kd_nM'], errors='coerce')
    ub = pd.to_numeric(F['sc50_ci_ub_nM'], errors='coerce')
    F['label_an_10nM'] = np.where(F['cohort'] == 'AN', np.where(kd < 10, 1.0, 0.0), np.nan)
    F['label_cao_sc50_10nM'] = np.where(F['cohort'] == 'CAO', np.where(ub <= 10, 1.0, 0.0), np.nan)
    for c in ['label', 'label_high100', 'label_10nM', 'label_an_10nM', 'label_cao_sc50_10nM']:
        F[c] = pd.to_numeric(F[c], errors='coerce')
    return F


def _stable_hits(y, s, maxk=15):
    """Old v1 behaviour: stable sort, row order breaks ties."""
    n = len(y)
    order = np.lexsort((np.arange(n), -s))
    ys = y[order]
    return np.array([float(ys[:min(k, n)].sum()) for k in range(1, maxk + 1)])


def _tie_aware_hits(y, s, maxk=15):
    """Expected hits@k under random tie-breaking (score-tie fair)."""
    n = len(y)
    hits = np.zeros(maxk, float)
    if n == 0:
        return hits
    order = np.argsort(-s, kind='mergesort')
    ss = s[order]
    ys = y[order]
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
    n = len(y); npos = float(np.nansum(y))
    nan15 = np.full(15, np.nan)
    out = dict(n=n, npos=npos, AUPRC=np.nan, AUROC=np.nan, Hits10=np.nan, EF10=np.nan, P10=np.nan,
               AU_Hits_1_15=np.nan, head_hits_Keff=np.nan, HitRateMax=np.nan, EFMax=np.nan,
               Hits_arr=nan15, P_arr=nan15, EF_arr=nan15,
               Hits10_stable=np.nan, P10_stable=np.nan, EF10_stable=np.nan,
               AU_Hits_1_15_stable=np.nan, head_hits_Keff_stable=np.nan,
               HitRateMax_stable=np.nan, EFMax_stable=np.nan,
               Hits_arr_stable=nan15, P_arr_stable=nan15, EF_arr_stable=nan15)
    if n == 0:
        return out
    if 0 < npos < n:
        out['AUPRC'] = float(average_precision_score(y, s)); out['AUROC'] = float(roc_auc_score(y, s))
    hits_e = _tie_aware_hits(y, s, 15)
    hits_s = _stable_hits(y, s, 15)
    denom = np.array([max(1, min(k, n)) for k in range(1, 16)], float)
    ps_e = hits_e / denom; ps_s = hits_s / denom
    prev = npos / n
    efs_e = ps_e / prev if npos > 0 else np.full(15, np.nan)
    efs_s = ps_s / prev if npos > 0 else np.full(15, np.nan)
    out['Hits10'] = float(hits_e[9]); out['P10'] = float(ps_e[9]); out['EF10'] = float(efs_e[9])
    out['Hits_arr'] = hits_e; out['P_arr'] = ps_e; out['EF_arr'] = efs_e
    out['Hits10_stable'] = float(hits_s[9]); out['P10_stable'] = float(ps_s[9]); out['EF10_stable'] = float(efs_s[9])
    out['Hits_arr_stable'] = hits_s; out['P_arr_stable'] = ps_s; out['EF_arr_stable'] = efs_s
    if npos > 0:
        Keff = int(min(15, max(1, npos)))
        out['K_eff'] = Keff
        out['AU_Hits_1_15'] = float(np.trapezoid(hits_e, x=np.arange(1, 16)))
        out['AU_Hits_1_15_stable'] = float(np.trapezoid(hits_s, x=np.arange(1, 16)))
        head_e = float(hits_e[Keff - 1]); head_s = float(hits_s[Keff - 1])
        out['head_hits_Keff'] = head_e
        out['head_hits_Keff_stable'] = head_s
        out['HitRateMax'] = head_e / min(Keff, npos)
        out['HitRateMax_stable'] = head_s / min(Keff, npos)
        out['EFMax'] = (head_e / min(Keff, n)) / prev
        out['EFMax_stable'] = (head_s / min(Keff, n)) / prev
    return out


def random_target(n, npos):
    out = dict(n=n, npos=npos, AUPRC=np.nan, AUROC=np.nan)
    if n <= 0:
        out.update(Hits10=np.nan, EF10=np.nan, P10=np.nan, Hits10_stable=np.nan, EF10_stable=np.nan,
                   P10_stable=np.nan, AU_Hits_1_15_stable=np.nan, head_hits_Keff_stable=np.nan,
                   HitRateMax_stable=np.nan, EFMax_stable=np.nan)
        return out, np.full(15, np.nan), np.full(15, np.nan), np.full(15, np.nan)
    p = npos / n
    if 0 < npos < n:
        out['AUPRC'] = float(p); out['AUROC'] = 0.5
    hits = np.array([min(k, n) * p for k in range(1, 16)])
    ps = np.full(15, p); efs = np.ones(15)
    out['Hits10'] = float(hits[9]); out['P10'] = float(p); out['EF10'] = 1.0
    out['Hits10_stable'] = out['Hits10']; out['P10_stable'] = p; out['EF10_stable'] = 1.0
    if npos > 0:
        Keff = int(min(15, max(1, npos)))
        out['AU_Hits_1_15'] = float(np.trapezoid(hits, x=np.arange(1, 16)))
        out['head_hits_Keff'] = min(Keff, n) * p
        out['HitRateMax'] = p
        out['EFMax'] = 1.0
        out['K_eff'] = Keff
        out['AU_Hits_1_15_stable'] = out['AU_Hits_1_15']
        out['head_hits_Keff_stable'] = out['head_hits_Keff']
        out['HitRateMax_stable'] = p
        out['EFMax_stable'] = 1.0
    return out, hits, ps, efs


def make_blocks():
    B = []
    for mode in ['static', '4a']:
        sc = 'dev_static' if mode == 'static' else 'dev_4a'
        for subset in ['full', 'std1043']:
            for coh in DEV_COHORTS:
                B.append(dict(score_set=sc, mode=mode, subset=subset, group=coh, cohorts=[coh],
                              endpoint='label_binary', label_col='label'))
                if coh == 'AN':
                    B.append(dict(score_set=sc, mode=mode, subset=subset, group=coh, cohorts=[coh],
                                  endpoint='an_10nM', label_col='label_an_10nM'))
                if coh == 'CAO':
                    B.append(dict(score_set=sc, mode=mode, subset=subset, group=coh, cohorts=[coh],
                                  endpoint='high100', label_col='label_high100'))
                    B.append(dict(score_set=sc, mode=mode, subset=subset, group=coh, cohorts=[coh],
                                  endpoint='cao_sc50_10nM', label_col='label_cao_sc50_10nM'))
            for g, cohs in DEV_SETS.items():
                B.append(dict(score_set=sc, mode=mode, subset=subset, group=g, cohorts=cohs,
                              endpoint='label_binary', label_col='label'))
                if g == 'Cao':
                    B.append(dict(score_set=sc, mode=mode, subset=subset, group=g, cohorts=cohs,
                                  endpoint='high100', label_col='label_high100'))
                    B.append(dict(score_set=sc, mode=mode, subset=subset, group=g, cohorts=cohs,
                                  endpoint='cao_sc50_10nM', label_col='label_cao_sc50_10nM'))
    for coh in EXT_COHORTS:
        B.append(dict(score_set='external', mode='static', subset='full', group=coh, cohorts=[coh],
                      endpoint='label_binary', label_col='label'))
        if coh == 'ABG':
            B.append(dict(score_set='external', mode='static', subset='full', group=coh, cohorts=[coh],
                          endpoint='high100', label_col='label_high100'))
            B.append(dict(score_set='external', mode='static', subset='full', group=coh, cohorts=[coh],
                          endpoint='10nM', label_col='label_10nM'))
    B.append(dict(score_set='external', mode='static', subset='full', group='BINDINGGYM',
                  cohorts=['BINDINGGYM'], endpoint='dms_top10', label_col='__dms_top10__'))
    return B


def block_data(F, b):
    d = F[(F['_scoreset'] == b['score_set']) & (F['mode'] == b['mode']) &
          (F['cohort'].isin(b['cohorts']))].copy()
    if b['subset'] == 'std1043':
        d = d[d['in_std1043']]
    if b['label_col'] == '__dms_top10__':
        sc = pd.to_numeric(d['dms_score'], errors='coerce')
        d = d.assign(_y=np.nan)
        for (co, t), g in d.groupby(['cohort', 'target']):
            s = sc.loc[g.index]
            if s.notna().sum() < 5:
                continue
            thr = float(np.quantile(s.dropna(), 0.90))
            d.loc[g.index, '_y'] = (s >= thr).astype(float)
        d['_label'] = d['_y']
    else:
        d['_label'] = pd.to_numeric(d[b['label_col']], errors='coerce')
    d = d[d['_label'].notna()]
    return d


def eval_block(d, score_col, baseline_name):
    rows = []
    for (co, t), g in d.groupby(['cohort', 'target']):
        s = pd.to_numeric(g[score_col], errors='coerce').to_numpy(float)
        y = g['_label'].to_numpy(float)
        m = target_metrics(y, s)
        m.update(cohort=co, group_id=f'{co}|{t}', target=t, baseline=baseline_name)
        rows.append(m)
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    per = pd.DataFrame(rows)
    per = per[per['n'] > 0].reset_index(drop=True)
    # Random on the same effective rows
    rr = []
    for (co, t), g in d.groupby(['cohort', 'target']):
        s = pd.to_numeric(g[score_col], errors='coerce').to_numpy(float)
        y = g['_label'].to_numpy(float)
        ok = np.isfinite(y) & np.isfinite(s)
        n = int(ok.sum()); npos = float(y[ok].sum())
        m, hits, ps, efs = random_target(n, npos)
        m.update(cohort=co, group_id=f'{co}|{t}', target=t, baseline='Random')
        rr.append(m)
    rper = pd.DataFrame(rr) if rr else pd.DataFrame()
    if len(rper):
        rper = rper[rper['n'] > 0].reset_index(drop=True)
    return per, rper


def aggregate(per, topk):
    """Aggregate per-target rows into one summary row (k is handled by caller)."""
    mixed = per[(per.npos > 0) & (per.npos < per.n)]
    pos = per[per.npos > 0]
    out = {}
    out['AUPRC'] = float(mixed['AUPRC'].mean()) if len(mixed) else np.nan
    out['AUROC'] = float(mixed['AUROC'].mean()) if len(mixed) else np.nan
    out['n_targets'] = int(per['group_id'].nunique())
    out['n_targets_mixed'] = int(mixed['group_id'].nunique())
    out['n_targets_pos'] = int(pos['group_id'].nunique())
    out['n_designs'] = int(per['n'].sum())
    out['n_pos'] = float(per['npos'].sum())
    out['AU_Hits_1_15'] = float(pos['AU_Hits_1_15'].mean()) if len(pos) else np.nan
    out['AU_Hits_1_15_total'] = float(pos['AU_Hits_1_15'].sum()) if len(pos) else np.nan
    out['head_hits_Keff'] = float(pos['head_hits_Keff'].sum()) if len(pos) else np.nan
    out['HitRateMax'] = float(pos['HitRateMax'].mean()) if len(pos) else np.nan
    out['EFMax'] = float(pos['EFMax'].mean()) if len(pos) else np.nan
    out['AU_Hits_1_15_stable'] = float(pos['AU_Hits_1_15_stable'].mean()) if len(pos) else np.nan
    out['AU_Hits_1_15_total_stable'] = float(pos['AU_Hits_1_15_stable'].sum()) if len(pos) else np.nan
    out['head_hits_Keff_stable'] = float(pos['head_hits_Keff_stable'].sum()) if len(pos) else np.nan
    out['HitRateMax_stable'] = float(pos['HitRateMax_stable'].mean()) if len(pos) else np.nan
    out['EFMax_stable'] = float(pos['EFMax_stable'].mean()) if len(pos) else np.nan
    return out


def per_target_from_per(per, b):
    out = []
    for _, r in per.iterrows():
        out.append(dict(score_set=b['score_set'], mode=b['mode'], subset=b['subset'], group=b['group'],
                        endpoint=b['endpoint'], baseline=r['baseline'], cohort=r['cohort'], group_id=r['group_id'],
                        target=r['target'], n=int(r['n']), npos=float(r['npos']),
                        AUPRC=r['AUPRC'], AUROC=r['AUROC'],
                        Hits10=r['Hits10'], EF10=r['EF10'], P10=r['P10'], HitRateMax=r['HitRateMax'],
                        Hits10_stable=r['Hits10_stable'], EF10_stable=r['EF10_stable'],
                        P10_stable=r['P10_stable'], HitRateMax_stable=r['HitRateMax_stable']))
    return out


def robustness_4a(F, scores):
    st = F[(F['_scoreset'] == 'dev_static')].set_index(['cohort', 'design_id'])
    fo = F[(F['_scoreset'] == 'dev_4a')].set_index(['cohort', 'design_id'])
    common = st.index.intersection(fo.index)
    sub = st.loc[common].reset_index()
    rows = []
    for (co, t), g in sub.groupby(['cohort', 'target']):
        idx = pd.MultiIndex.from_arrays([g['cohort'], g['design_id']])
        f4 = fo.loc[idx]
        for sc in scores:
            a = pd.to_numeric(g[sc], errors='coerce').to_numpy(float)
            b = pd.to_numeric(f4[sc], errors='coerce').to_numpy(float)
            ok = np.isfinite(a) & np.isfinite(b)
            aa = a[ok]; bb = b[ok]
            rho = float(spearmanr(aa, bb).correlation) if len(aa) >= 3 and np.std(aa) > 0 and np.std(bb) > 0 else np.nan
            kk = min(10, len(aa))
            oa = np.argsort(-aa, kind='stable')[:kk]; ob = np.argsort(-bb, kind='stable')[:kk]
            ov = len(set(oa.tolist()) & set(ob.tolist())) / kk * 100 if kk else np.nan
            rows.append(dict(cohort=co, group_id=f'{co}|{t}', target=t, baseline=sc, n=int(ok.sum()),
                             spearman_static_4a=rho, top10_overlap_pct=ov))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / 'baselines_4a_robustness.csv', index=False)
    S = R.groupby('baseline', as_index=False).agg(mean_spearman=('spearman_static_4a', 'mean'),
                                                   median_spearman=('spearman_static_4a', 'median'),
                                                   mean_top10_overlap_pct=('top10_overlap_pct', 'mean'),
                                                   n_targets=('spearman_static_4a', 'count'))
    # perturbation-invariance and tie diagnostics (per baseline, all dev rows)
    sub_st = st.loc[common]; sub_fo = fo.loc[common]
    diag = []
    for sc in scores:
        a = pd.to_numeric(sub_st[sc], errors='coerce').to_numpy(float)
        b = pd.to_numeric(sub_fo[sc], errors='coerce').to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b)
        changed_frac = float(np.mean(np.abs(a[ok] - b[ok]) > 1e-12)) if ok.sum() else np.nan
        allst = pd.to_numeric(F.loc[F['_scoreset'] == 'dev_static', sc], errors='coerce').dropna().to_numpy(float)
        if len(allst):
            vals, cnts = np.unique(allst, return_counts=True)
            max_tie = float(cnts.max() / len(allst))
        else:
            max_tie = np.nan
        diag.append(dict(baseline=sc, n_common=int(ok.sum()), changed_frac=changed_frac,
                         perturbation_invariant=bool(ok.sum() > 0 and changed_frac == 0.0),
                         max_tie_fraction_static=max_tie, tie_heavy=bool(max_tie > 0.5) if np.isfinite(max_tie) else False))
    S = S.merge(pd.DataFrame(diag), on='baseline', how='left')
    S.to_csv(OUT / 'baselines_4a_robustness_summary.csv', index=False)
    SC = R.groupby(['cohort', 'baseline'], as_index=False).agg(mean_spearman=('spearman_static_4a', 'mean'),
                                                                mean_top10_overlap_pct=('top10_overlap_pct', 'mean'),
                                                                n_targets=('spearman_static_4a', 'count'))
    SC.to_csv(OUT / 'baselines_4a_robustness_by_cohort.csv', index=False)
    return S


def quantitative(F, scores):
    rows = []
    dev = F[F['_scoreset'].isin(['dev_static', 'dev_4a'])]
    ext = F[F['_scoreset'] == 'external']

    def add_endpoint(frame, cohort, endpoint, aff_col, mode_filter=None, only_pos=False, score_name='kd'):
        frame = frame[frame['cohort'] == cohort]
        if mode_filter:
            frame = frame[frame['mode'] == mode_filter]
        if 'mode' in frame and not mode_filter:
            modes = sorted(frame['mode'].unique())
        else:
            modes = [mode_filter] if mode_filter else ['static']
        for mode in modes:
            f = frame[frame['mode'] == mode]
            aff = pd.to_numeric(f[aff_col], errors='coerce').to_numpy(float)
            # aff_col should already be -log10 affinity
            if len(f) == 0:
                continue
            for scope in ['pooled', 'target']:
                if scope == 'pooled':
                    groups = [('POOLED', f)]
                else:
                    groups = [(str(t), g) for t, g in f.groupby('target')]
                for tname, g in groups:
                    for sc in scores:
                        a = pd.to_numeric(g[sc], errors='coerce').to_numpy(float)
                        y = pd.to_numeric(g[aff_col], errors='coerce').to_numpy(float)
                        ok = np.isfinite(a) & np.isfinite(y)
                        n = int(ok.sum())
                        if n < 3 or np.std(a[ok]) < 1e-12 or np.std(y[ok]) < 1e-12:
                            sp = pr = kt = np.nan
                        else:
                            sp = float(spearmanr(a[ok], y[ok]).correlation)
                            pr = float(pearsonr(a[ok], y[ok])[0])
                            kt = float(kendalltau(a[ok], y[ok]).correlation)
                        rows.append(dict(score_set=f['_scoreset'].iloc[0], mode=mode, cohort=cohort,
                                         endpoint=endpoint, score_name=score_name, target=tname, scope=scope,
                                         baseline=sc, n=n, only_positive=only_pos,
                                         spearman=sp, pearson=pr, kendall=kt))

    def aff_from_kd(frame):
        kd = pd.to_numeric(frame['kd_nM'], errors='coerce').to_numpy(float)
        return np.where(kd > 0, -np.log10(kd), np.nan)

    # dev cohorts
    for coh, only_pos in [('AN', True), ('PB', False)]:
        d = dev[dev['cohort'] == coh].copy()
        d['_aff'] = aff_from_kd(d)
        add_endpoint(d, coh, 'kd', '_aff', only_pos=only_pos)
    cao = dev[dev['cohort'] == 'CAO'].copy()
    ub = pd.to_numeric(cao['sc50_ci_ub_nM'], errors='coerce').to_numpy(float)
    cao['_aff'] = np.where(np.isfinite(ub) & (ub > 0), -np.log10(ub), np.nan)
    add_endpoint(cao, 'CAO', 'sc50_upper', '_aff', score_name='sc50_upper')
    # external KD cohorts
    for coh, only_pos in [('ABG', True), ('BENCHBENCH', True), ('EGFR_R2', True), ('SCORPION', False)]:
        d = ext[ext['cohort'] == coh].copy()
        d['_aff'] = aff_from_kd(d)
        add_endpoint(d, coh, 'kd', '_aff', only_pos=only_pos)
    # BindingGYM DMS (higher_is_better)
    d = ext[ext['cohort'] == 'BINDINGGYM'].copy()
    d['_aff'] = pd.to_numeric(d['dms_score'], errors='coerce')
    for mode in ['static']:
        f = d
        for scope in ['pooled', 'target']:
            groups = [('POOLED', f)] if scope == 'pooled' else [(str(t), g) for t, g in f.groupby('target')]
            for tname, g in groups:
                for sc in scores:
                    a = pd.to_numeric(g[sc], errors='coerce').to_numpy(float)
                    y = pd.to_numeric(g['dms_score'], errors='coerce').to_numpy(float)
                    ok = np.isfinite(a) & np.isfinite(y)
                    n = int(ok.sum())
                    if n < 3 or np.std(a[ok]) < 1e-12 or np.std(y[ok]) < 1e-12:
                        sp = pr = kt = np.nan
                    else:
                        sp = float(spearmanr(a[ok], y[ok]).correlation)
                        pr = float(pearsonr(a[ok], y[ok])[0])
                        kt = float(kendalltau(a[ok], y[ok]).correlation)
                    rows.append(dict(score_set='external', mode='static', cohort='BINDINGGYM',
                                     endpoint='dms_score', score_name='BindingGYM_DMS_score', target=tname,
                                     scope=scope, baseline=sc, n=n, only_positive=False,
                                     spearman=sp, pearson=pr, kendall=kt))
    Q = pd.DataFrame(rows)
    Q.to_csv(OUT / 'baselines_quantitative_corr.csv', index=False)
    return Q


def main():
    F = load_all()
    print('loaded score rows', F.shape, F.groupby('_scoreset').size().to_dict(), flush=True)
    scores = [c for c in BASE_SCORES if c in F.columns]
    scores_extra = [c for c in EXTRA_SCORES if c in F.columns]
    all_scores = scores + scores_extra
    blocks = make_blocks()
    summary_rows = []
    per_rows = []
    coverage = []
    for b in blocks:
        d = block_data(F, b)
        if len(d) == 0:
            continue
        for sc in all_scores:
            if sc not in d.columns:
                continue
            per, rper = eval_block(d, sc, sc)
            if len(per) == 0:
                continue
            per_rows.extend(per_target_from_per(per, b))
            agg = aggregate(per, None)
            for k in KS:
                row = dict(score_set=b['score_set'], mode=b['mode'], subset=b['subset'], group=b['group'],
                           endpoint=b['endpoint'], baseline=sc, k=k, **agg)
                # per-k additions
                pos = per[per.npos > 0]
                row['Hits_at_k'] = float(pos['Hits_arr'].map(lambda a: a[k - 1]).sum()) if len(pos) else np.nan
                row['macro_P_at_k'] = float(pos['P_arr'].map(lambda a: a[k - 1]).mean()) if len(pos) else np.nan
                row['macro_EF_at_k'] = float(pos['EF_arr'].map(lambda a: a[k - 1]).mean()) if len(pos) else np.nan
                row['Hits_at_k_stable'] = float(pos['Hits_arr_stable'].map(lambda a: a[k - 1]).sum()) if len(pos) else np.nan
                row['macro_P_at_k_stable'] = float(pos['P_arr_stable'].map(lambda a: a[k - 1]).mean()) if len(pos) else np.nan
                row['macro_EF_at_k_stable'] = float(pos['EF_arr_stable'].map(lambda a: a[k - 1]).mean()) if len(pos) else np.nan
                row['tie_policy'] = 'expected_random_tie_break'
                summary_rows.append(row)
        # One theoretical Random row per block, on all labelled rows of the block
        d_rand = d.assign(_dummy_score=0.0)
        _, rper = eval_block(d_rand, '_dummy_score', 'Random')
        if len(rper):
            ragg = aggregate(rper, None)
            for k in KS:
                row = dict(score_set=b['score_set'], mode=b['mode'], subset=b['subset'], group=b['group'],
                           endpoint=b['endpoint'], baseline='Random', k=k, **ragg)
                hk = []; pk = []; ek = []
                for _, rr in rper.iterrows():
                    if rr['npos'] <= 0:
                        continue
                    mm, hits, ps, efs = random_target(int(rr['n']), float(rr['npos']))
                    hk.append(hits[k - 1]); pk.append(ps[k - 1]); ek.append(efs[k - 1])
                row['Hits_at_k'] = float(np.sum(hk)) if hk else np.nan
                row['macro_P_at_k'] = float(np.mean(pk)) if pk else np.nan
                row['macro_EF_at_k'] = float(np.mean(ek)) if ek else np.nan
                row['Hits_at_k_stable'] = row['Hits_at_k']
                row['macro_P_at_k_stable'] = row['macro_P_at_k']
                row['macro_EF_at_k_stable'] = row['macro_EF_at_k']
                row['tie_policy'] = 'theoretical_expectation'
                summary_rows.append(row)
        # coverage QA
        for sc in all_scores:
            if sc not in d.columns:
                continue
            coverage.append(dict(score_set=b['score_set'], mode=b['mode'], subset=b['subset'], group=b['group'],
                                 endpoint=b['endpoint'], baseline=sc, n_rows=len(d),
                                 n_finite=int(pd.to_numeric(d[sc], errors='coerce').notna().sum()),
                                 coverage=float(pd.to_numeric(d[sc], errors='coerce').notna().mean())))
        print('block done', b['score_set'], b['mode'], b['subset'], b['group'], b['endpoint'], len(d), flush=True)
    S = pd.DataFrame(summary_rows)
    S.to_csv(OUT / 'baselines_summary_all_cohorts.csv', index=False)
    P = pd.DataFrame(per_rows)
    P.to_csv(OUT / 'baselines_per_target_metrics.csv', index=False)
    pd.DataFrame(coverage).to_csv(OUT / 'baselines_coverage_qa.csv', index=False)
    print('summary', S.shape, 'per_target', P.shape, 'coverage', len(coverage), flush=True)
    R = robustness_4a(F, all_scores)
    print('4A robustness', R.shape, flush=True)
    Q = quantitative(F, [c for c in all_scores if c not in ('confidence_score',)])
    print('quant', Q.shape, flush=True)
    print(S[(S['k'] == 10) & (S['score_set'] == 'dev_static') & (S['subset'] == 'full') &
             (S['group'] == 'ALL5') & (S['endpoint'] == 'label_binary')]
          [['baseline', 'AUPRC', 'AUROC', 'Hits_at_k', 'macro_EF_at_k']].sort_values('AUPRC', ascending=False).to_string(index=False))


if __name__ == '__main__':
    main()
