"""Generate BASELINES_FROZEN_REPORT.md from the evaluated baseline metrics."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

_TOOL_DIR = Path(__file__).resolve().parent
BASE = Path(os.environ.get('BASELINES_V2_BASE', str(_TOOL_DIR.parent)))
OUT = Path(os.environ.get('BASELINES_OUT', str(BASE)))
OUT.mkdir(parents=True, exist_ok=True)
M = BASE / 'metrics'
S = pd.read_csv(M / 'baselines_summary_all_cohorts.csv')
P = pd.read_csv(M / 'baselines_per_target_metrics.csv')
Q = pd.read_csv(M / 'baselines_quantitative_corr.csv')
R = pd.read_csv(M / 'baselines_4a_robustness.csv')
RS = pd.read_csv(M / 'baselines_4a_robustness_summary.csv')
CQ = pd.read_csv(M / 'baselines_coverage_qa.csv')
man = pd.read_csv(BASE / 'baselines_manifest.csv', low_memory=False)
smoke = json.loads((BASE / 'smoke_gate.json').read_text(encoding='utf-8'))

GROUPS = ['ALL5', 'nonCao', 'PB+AN', 'Cao', 'AN', 'PB', 'CAO', 'WATSON', 'BENNETT',
          'ABG', 'BENCHBENCH', 'EGFR_R2', 'PDBENCH', 'SCORPION']
DEV_GROUPS = ['ALL5', 'nonCao', 'PB+AN', 'Cao', 'AN', 'PB', 'CAO', 'WATSON', 'BENNETT']
CONF3 = ['CAO', 'WATSON', 'BENNETT']
BASELINES = ['ipTM', 'ranking_confidence', 'neg_pAE_interaction', 'neg_min_pAE', 'interface_pLDDT',
             'binder_pLDDT', 'ipSAE_min', 'ipSAE_max', 'pDockQ', 'pDockQ2', 'dSASA',
             'interface_contacts_8A', 'interface_hbonds', 'neg_clash_count']


def fmt_table(df, floatfmt='.4f'):
    try:
        return df.to_markdown(index=False, floatfmt=floatfmt)
    except Exception:
        return df.to_string(index=False)


def pivot(score_set, mode, subset, endpoint, value, k=10, groups=None):
    d = S[(S['score_set'] == score_set) & (S['mode'] == mode) & (S['subset'] == subset) &
          (S['endpoint'] == endpoint) & (S['k'] == k)]
    if groups is not None:
        d = d[d['group'].isin(groups)]
    p = d.pivot_table(index='baseline', columns='group', values=value, aggfunc='first')
    gs = [g for g in (groups or GROUPS) if g in p.columns]
    p = p.reindex(columns=gs)
    order = [b for b in BASELINES if b in p.index] + (['Random'] if 'Random' in p.index else [])
    extra = [b for b in p.index if b not in order]
    return p.reindex(order + extra)


def main():
    L = []
    A = L.append
    A('# Baselines Freeze Report v2（全本地 16,520 条复合物 · 14 个 CPU 基线 + Random）')
    A('')
    A('> 运行日期：2026-12-18（Asia/Shanghai）；**v2 审计更正版**（见 `BASELINE_AUDIT_AND_CORRECTIONS.md`）。')
    A('> **v2 更正**：① `ranking_confidence` 改为标准 `0.8*ipTM + 0.2*pTM`（原 v1 误用 Boltz `confidence_score`）；② Hits@k / P@k / EF@k 主指标改为**分数并列感知的期望值**（并列随机破序期望），同时保留 `_stable` 稳定排序列；③ 报告表格保留 baseline 列并显式标注覆盖率；④ 4A 不变基线（confidence/pLDDT）加标记；⑤ EGFR_R2 KD 方向经原始 `log10_KD_nM=log10(KD_nM)` 校验，无符号错误。')
    A('> v1 已归档为 `frozen_baselines_v1_superseded/`；本目录为当前 canonical 冻结版。')
    A('> 本报告由 `evaluate_baselines.py` 的产出自动汇总；完整逐靶/逐端点数值见 `metrics/` 下 CSV。')
    A('> 分数方向：所有基线均为“越高越强”（`-PAE` 等已显式取负）。')
    A('')
    A('## 1. 数据覆盖与端点')
    A('')
    cnt = man.groupby(['subset', 'mode', 'cohort']).size().reset_index(name='n')
    A(fmt_table(cnt))
    A('')
    lab = man.groupby(['subset', 'mode', 'cohort']).agg(
        n=('uid', 'size'), label_pos=('label', lambda x: float(pd.to_numeric(x, errors='coerce').sum())),
        label_avail=('label', lambda x: int(pd.to_numeric(x, errors='coerce').notna().sum())),
        kd_avail=('kd_nM', lambda x: int(pd.to_numeric(x, errors='coerce').notna().sum())),
        confidence_avail=('confidence_path', lambda x: int(x.notna().sum()))).reset_index()
    A(fmt_table(lab, floatfmt='.0f'))
    A('')
    A('- 开发集：5,350 static + 5,350 4A rep1（AN/PB/CAO/WATSON/BENNETT）。')
    A('- 外部 Boltz-2 留出集：5,820 static（ABG 449、BenchBench-VHH 2,853、BindingGYM BH3 1,036、EGFR R2 400、PDBench task_008 27、Scorpion toxin 1,055）。')
    A('- `label` 端点沿用各队列原始定义：AN=`binder_final`，PB=`Kd<=10nM`，CAO=`binder_400_nM`，WATSON/BENNETT=Overath binary；CAO `<100nM` 用 `label_high100`、`<10nM` 用 SC50 95% 上界（记为 `Cao 10nM`），AN 另给 `KD<10nM`。AbGround 使用 `positive vs negative`、`KD<100nM`、`KD<10nM`；BindingGYM 为连续 DMS 分数，并定义各靶 Top-10% 为阳性。')
    A('- 置信度基线（`ipTM`、`ranking_confidence`）来自 Boltz confidence JSON：开发集 CAO/WATSON/BENNETT（`CONF3`，3,165 行/模式）与全部外部池有原生值；**AN 与 PB 本地无 confidence JSON，为 NaN，未补零**（覆盖率见第 6 节 QA 表）。')
    A('- `ranking_confidence`（v2 修正）：标准定义 **`0.8*ipTM + 0.2*pTM`**。`confidence_score` 是 Boltz 原生综合分（实测 `0.8*complex_pLDDT + 0.2*ipTM`），作为额外列保留；**二者不得混用**。')
    A('- **PyRosetta_ddG / PyRosetta_SC**：v1 冻结时未安装，记为 `NOT_INSTALLED`；之后在 WSL 安装 PyRosetta 并另存补充分数/报告于 `frozen_rosetta_supplement/`。本冻结表仍只包含 14 个 CPU 基线 + confidence_score + Random。')
    A('')
    A('## 2. 50 条 Smoke 门禁')
    A('')
    sm = pd.DataFrame([
        ('样本数', smoke.get('n_rows')), ('错误数', smoke.get('n_errors')),
        ('单条平均耗时 (s)', smoke.get('time_mean_s')), ('单条最大耗时 (s)', smoke.get('time_max_s')),
        ('峰值 RSS (MB/worker)', smoke.get('rss_max_mb')),
        ('ipSAE_min 独立参考最大绝对差', smoke.get('ipsae_absdiff_max')),
        ('dSASA 最小值 (Å²)', smoke.get('dsasa_min')), ('dSASA 负值数', smoke.get('dsasa_negative_count')),
        ('门禁通过', smoke.get('pass_all')),
    ], columns=['门禁项', '结果'])
    A(fmt_table(sm))
    A('')
    A('- dSASA 采用重原子 Shrake–Rupley（probe=1.4 Å、64 个 Fibonacci 球面点、vdW 半径按元素）；为提速使用“仅界面壳层原子”的精确等价计算：只在有跨链邻居（R_i+max R_j）的原子壳上计算孤立链与复合物的埋藏差，未选原子的 ΔSASA 恒为 0。该方法在抽样上与原三项全原子 SASA 结果相差 <1e-10 Å²。')
    A('- `ipSAE_min` 的独立参考实现直接按 `max(1, 1.24(max(n,16)-15)^(1/3)-1.8)`、PAE<10 Å、逐行平均后取双向最小计算，与实现的最大绝对差为 0。')
    A('')
    A('## 3. 各队列全基线排行榜（静态主端点，full，k=10）')
    A('')
    A('**覆盖率警告（先读）**：`ipTM`、`ranking_confidence`、`confidence_score` 在开发集只覆盖 **CAO/WATSON/BENNETT（CONF3，3,165 行/模式，45 个靶）**；AN/PB 本地无 confidence JSON，均为 NaN，未补零。下表 ALL5/nonCao/PB+AN/AN/PB 中这些基线的数值只来自各自可用的靶点/设计（n_designs 见表 3.0），**不能与 5 队列全覆盖的基线直接比较**；公平对照仅看 §3.5 的 CONF3 子集或单队列列。外部 5 个二分类队列的 confidence 覆盖率均为 1.0。')
    A('')
    cov = S[(S['score_set'] == 'dev_static') & (S['mode'] == 'static') & (S['subset'] == 'full') &
            (S['endpoint'] == 'label_binary') & (S['k'] == 10)]
    if len(cov):
        cp = cov.pivot_table(index='baseline', columns='group', values='n_designs', aggfunc='first')
        cp = cp.reindex(columns=[g for g in GROUPS if g in cp.columns])
        A('**表 3.0｜static full binary 各基线进入指标计算的 n_designs（不是总行数；行数见 `baselines_coverage_qa.csv`）**')
        A('')
        A(fmt_table(cp.reset_index(), '.0f'))
        A('')
    A('### 3.1 AUPRC（macro over mixed targets；Random 为该混合靶点集的平均阳性率）')
    A('')
    A(fmt_table(pivot('dev_static', 'static', 'full', 'label_binary', 'AUPRC', groups=GROUPS).reset_index()))
    A('')
    A(fmt_table(pivot('external', 'static', 'full', 'label_binary', 'AUPRC', groups=['ABG', 'BENCHBENCH', 'EGFR_R2', 'PDBENCH', 'SCORPION']).reset_index()))
    A('')
    A('### 3.2 AUROC')
    A('')
    A(fmt_table(pivot('dev_static', 'static', 'full', 'label_binary', 'AUROC', groups=GROUPS).reset_index()))
    A('')
    A(fmt_table(pivot('external', 'static', 'full', 'label_binary', 'AUROC', groups=['ABG', 'BENCHBENCH', 'EGFR_R2', 'PDBENCH', 'SCORPION']).reset_index()))
    A('')
    A('### 3.3 Hits@10（总命中数）与 macro EF@10')
    A('')
    A(fmt_table(pivot('dev_static', 'static', 'full', 'label_binary', 'Hits_at_k', groups=GROUPS).reset_index()))
    A('')
    A(fmt_table(pivot('dev_static', 'static', 'full', 'label_binary', 'macro_EF_at_k', groups=GROUPS).reset_index()))
    A('')
    A('### 3.4 每队列 Top-5 基线（按 static full binary 的 AUPRC）')
    A('')
    top_rows = []
    groups_all = GROUPS
    for g in groups_all:
        sc = 'dev_static' if g in DEV_GROUPS else 'external'
        for ep in (['label_binary', 'high100'] if g == 'Cao' else (['label_binary', 'high100'] if g == 'ABG' else ['label_binary'])):
            d = S[(S['score_set'] == sc) & (S['mode'] == 'static') & (S['subset'] == 'full') &
                  (S['endpoint'] == ep) & (S['k'] == 10) & (S['group'] == g) & (S['baseline'] != 'Random')]
            if len(d) == 0:
                continue
            d = d.sort_values('AUPRC', ascending=False).head(5)
            tot = S[(S['score_set'] == sc) & (S['mode'] == 'static') & (S['subset'] == 'full') &
                    (S['endpoint'] == ep) & (S['k'] == 10) & (S['group'] == g) & (S['baseline'] == 'Random')]
            n_rows = int(tot['n_designs'].iloc[0]) if len(tot) else np.nan
            for rank, (_, r) in enumerate(d.iterrows(), 1):
                top_rows.append(dict(cohort_group=g, endpoint=ep, rank=rank, baseline=r['baseline'],
                                     AUPRC=r['AUPRC'], AUROC=r['AUROC'], Hits_at_10=r['Hits_at_k'],
                                     macro_EF_at_10=r['macro_EF_at_k'], n_designs=int(r.get('n_designs', np.nan)),
                                     n_rows=n_rows,
                                     coverage=(float(r['n_designs']) / n_rows) if (np.isfinite(n_rows) and n_rows) else np.nan))
    A(fmt_table(pd.DataFrame(top_rows)))
    A('')
    A('### 3.5 覆盖匹配对照：CONF3（CAO+WATSON+BENNETT，静态/4A）')
    A('')
    A('仅在 `ipTM`/`ranking_confidence` 实际有值的 3 个队列上比较全部基线（同一批设计、同一批靶点）；这是判断 confidence 基线强弱的唯一公平口径。')
    A('')
    for mode, sc in [('static', 'dev_static'), ('4a', 'dev_4a')]:
        parts = {}
        for metric, label in [('AUPRC', 'AUPRC'), ('AUROC', 'AUROC'), ('Hits_at_k', 'Hits@10'), ('macro_EF_at_k', 'EF@10')]:
            p = pivot(sc, mode, 'full', 'label_binary', metric, groups=['CONF3'])
            parts[label] = p['CONF3'] if 'CONF3' in p.columns else pd.Series(dtype=float)
        t = pd.DataFrame(parts).reset_index()
        if len(t):
            A(f'**{mode} — CONF3 主端点（static 为 3,165 行；4A 同）**')
            A('')
            A(fmt_table(t))
            A('')
    A('## 4. 额外端点与 4A 抗噪性')
    A('')
    A('### 4.1 CAO <100nM / <10nM 与 AbGround <100nM（static full，AUPRC/AUROC）')
    A('')
    for title, sc, ep, groups in [('CAO <100nM', 'dev_static', 'high100', ['Cao', 'CAO']),
                                   ('CAO <10nM', 'dev_static', 'cao_sc50_10nM', ['Cao', 'CAO']),
                                   ('AbGround <100nM', 'external', 'high100', ['ABG']),
                                   ('AN KD<10nM', 'dev_static', 'an_10nM', ['AN'])]:
        A(f'**{title}**')
        A('')
        p1 = pivot(sc, 'static', 'full', ep, 'AUPRC', groups=groups)
        p2 = pivot(sc, 'static', 'full', ep, 'AUROC', groups=groups)
        t = pd.concat([p1.add_prefix('AUPRC:'), p2.add_prefix('AUROC:')], axis=1).reset_index()
        A(fmt_table(t))
        A('')
    A('### 4.2 4A rep1（static vs 4A）')
    A('')
    A('**4A 口径警告**：4A 协议只对 PAE 和坐标做 0.5 Å 扰动，**不重算 confidence JSON，也不扰动 pLDDT**。因此 `ipTM`、`ranking_confidence`、`confidence_score`、`binder_pLDDT` 在 static 与 4A 上逐位相同，其 `Spearman=1.0000 / Top10=100%` 是**构造性不变**，不是抗噪能力；下表 `perturbation_invariant` 列已标出，4A 稳定性比较应排除这些行。`interface_pLDDT` 会随界面残基集合轻微变化，不属于完全不变。')
    A('')
    A('`tie_heavy=True` 的基线（如 `neg_clash_count`：92.3% 为 0）其 Top-10 重合率依赖并列打破顺序，只作诊断参考。')
    A('')
    A('**静态 vs 4A 的靶内 Spearman 与 Top-10 重合率（ALL5 dev，45 个有效靶）**')
    A('')
    rs_cols = [c for c in ['baseline', 'mean_spearman', 'median_spearman', 'mean_top10_overlap_pct', 'n_targets',
                           'n_common', 'changed_frac', 'perturbation_invariant', 'max_tie_fraction_static',
                           'tie_heavy'] if c in RS.columns]
    A(fmt_table(RS.sort_values(['perturbation_invariant', 'mean_spearman'], ascending=[True, False])[rs_cols]))
    A('')
    A('**4A 主端点 AUPRC/AUROC（full，k=10）**')
    A('')
    A(fmt_table(pivot('dev_4a', '4a', 'full', 'label_binary', 'AUPRC', groups=DEV_GROUPS).reset_index()))
    A('')
    A(fmt_table(pivot('dev_4a', '4a', 'full', 'label_binary', 'AUROC', groups=DEV_GROUPS).reset_index()))
    A('')
    A('**4A CAO <100nM AUPRC（full）**')
    A('')
    A(fmt_table(pivot('dev_4a', '4a', 'full', 'high100', 'AUPRC', groups=['Cao', 'CAO']).reset_index()))
    A('')
    A('## 5. 标准 1,043 池与外部定量端点')
    A('')
    A('### 5.1 1,043 标准池子集（static/4A，AUPRC/AUROC）')
    A('')
    for mode, sc in [('static', 'dev_static'), ('4a', 'dev_4a')]:
        A(f'**{mode}**')
        A('')
        p1 = pivot(sc, mode, 'std1043', 'label_binary', 'AUPRC', groups=['ALL5', 'nonCao', 'PB+AN', 'Cao', 'AN', 'PB', 'CAO', 'WATSON', 'BENNETT'])
        p2 = pivot(sc, mode, 'std1043', 'label_binary', 'AUROC', groups=['ALL5', 'nonCao', 'PB+AN', 'Cao', 'AN', 'PB', 'CAO', 'WATSON', 'BENNETT'])
        t = pd.concat([p1.add_prefix('AUPRC:'), p2.add_prefix('AUROC:')], axis=1).reset_index()
        A(fmt_table(t))
        A('')
    A('### 5.2 定量 KD / SC50：pooled Spearman（正值为更强结合）')
    A('')
    qd = Q[(Q['scope'] == 'pooled') & (Q['endpoint'].isin(['kd', 'sc50_upper']))]
    if len(qd):
        p = qd.pivot_table(index='baseline', columns=['cohort', 'endpoint'], values='spearman', aggfunc='first')
        p.columns = [f'{a}:{b}' for a, b in p.columns]
        A(fmt_table(p.reset_index()))
    A('')
    A('逐靶 Spearman/Pearson/Kendall 与样本量见 `baselines_quantitative_corr.csv`。AN 的 KD 仅阳性有值，CAO 使用 SC50 上界，Scorpion 的 KD 仅部分行可用；这些限制已在表内 `n`/`only_positive` 标注。')
    A('')
    A('- **EGFR_R2 定量 KD 方向核查**：`labels_master.csv` 中 EGFR_R2 的 `log10_KD_nM` 与 `log10(KD_nM)` 逐行完全一致（最大误差 0.0）；`KD_nM` 单位为 nM，阳性 53 行的范围为 1.207–10,000 nM。本报告使用 `-log10(KD_nM)`（越大越强），因此同一条基线与原始 `KD_nM` 的 Spearman 符号必然相反。**负相关是真实的阳性内排序结果，不是 -log10 符号翻转 bug**；该端点仅覆盖阳性内部（n=53），且含 10,000 nM 的弱阳性，解释需非常保守。')
    A('')
    A('### 5.3 BindingGYM BH3 连续 DMS（higher_is_better）')
    A('')
    qb = Q[(Q['cohort'] == 'BINDINGGYM') & (Q['endpoint'] == 'dms_score')]
    if len(qb):
        for scope in ['pooled', 'target']:
            d = qb[qb['scope'] == scope]
            if len(d) == 0:
                continue
            p = d.pivot_table(index='baseline', columns='target', values=['spearman', 'pearson', 'kendall'], aggfunc='first')
            A(f'**scope={scope}**')
            A('')
            A(fmt_table(p.reset_index()))
            A('')
        p10 = pivot('external', 'static', 'full', 'dms_top10', 'AUPRC', groups=['BINDINGGYM'])
        if len(p10):
            A('**Top-10% 强结合突变体二分类（AUPRC）**')
            A('')
            A(fmt_table(p10.reset_index()))
            A('')
    A('## 6. 覆盖率 QA（static full binary 块）')
    A('')
    c = CQ[(CQ['score_set'] == 'dev_static') & (CQ['mode'] == 'static') & (CQ['subset'] == 'full') &
           (CQ['endpoint'] == 'label_binary')]
    if len(c):
        p = c.pivot_table(index='baseline', columns='group', values='coverage', aggfunc='first')
        A(fmt_table(p.reset_index()))
    A('')
    ce = CQ[(CQ['score_set'] == 'external') & (CQ['mode'] == 'static') & (CQ['subset'] == 'full') &
            (CQ['endpoint'] == 'label_binary')]
    if len(ce):
        p = ce.pivot_table(index='baseline', columns='group', values='coverage', aggfunc='first')
        A(fmt_table(p.reset_index()))
    A('')
    A('注：AN/PB 的 `ipTM`/`ranking_confidence` 覆盖率为 0（本地无 confidence 文件）；其余队列为 1。所有指标在计算时自动跳过 NaN，未补零。')
    A('')
    A('## 7. 评测口径与注意事项')
    A('')
    A('- **并列分数处理（v2 主口径）**：主列 `Hits_at_k`、`macro_P_at_k`、`macro_EF_at_k`、`AU_Hits_1_15`、`head_hits_Keff`、`HitRateMax`、`EFMax` 使用**分数并列时的随机破序期望**（tie-aware expected）；同一套文件保留 `_stable` 列（v1 的稳定排序结果）供审计对比。AUPRC/AUROC 本身按 sklearn 阈值积分，对并列不敏感。')
    A('- **ranking_confidence（v2）** = `0.8*ipTM + 0.2*pTM`；`confidence_score` 是 Boltz 原生 `confidence_score`（实测 0.8*complex_pLDDT+0.2*ipTM），两者分开保留，不可混用。')
    A('- **覆盖率**：AN/PB 无 confidence JSON，`ipTM`/`ranking_confidence`/`confidence_score` 仅覆盖 CONF3；§3.5 给出 CONF3 同覆盖公平对照，§6 给出覆盖率表。缺失不补零。')
    A('- **4A 不变性**：4A 只扰动 PAE+坐标，`ipTM`/`ranking_confidence`/`confidence_score`/`binder_pLDDT` 的 4A Spearman=1 是构造性恒等，不是抗噪证据；见 §4.2 的 `perturbation_invariant` 列。')
    A('- **tie-heavy 基线**：`neg_clash_count` 等高度并列的基线，其 Top-10 重叠/EF 对并列破序敏感；v2 主指标用期望值，并标记 `tie_heavy`。')
    A('- 所有二分类/头部指标严格按 `(cohort, target_id)` 分组后汇总：AUPRC/AUROC 只在 `0<n_pos<n` 的混合靶点上取 macro 均值；Hits@k 在 `n_pos>=1` 靶点上求和；macro P@k / EF@k 在 `n_pos>=1` 靶点上取均值；Random 的 AUPRC 为同一混合靶点集平均阳性率、AUROC=0.5、EF@10=1、Hits@10 为精确期望。')
    A('- `ipSAE_min` 采用官方 `d0(n)=max(1, 1.24(max(n,16)-15)^(1/3)-1.8)`、PAE<10 Å、双向行最大值后取 min；`ipSAE_max` 取 max。')
    A('- `neg_pAE_interaction`：跨链 Cβ( GLY 用 Cα )<10 Å 残基对的对称 PAE 均值取负；`neg_min_pAE`：全跨链最小对称 PAE 取负。')
    A('- `pDockQ` 用 Cβ<8 Å 残基对数 N_if 与界面残基平均 pLDDT（0–100）；`pDockQ2` 用重原子<8 Å 残基对集合与 PAE 缩放均值。')
    A('- `interface_contacts_8A` 为跨链重原子<8 Å 的残基对数；`interface_hbonds` 为 DON–ACC 重原子 [2.4,3.5] Å 的对数；`neg_clash_count` 为跨链重原子 d<0.60(r_a+r_b) 的对数取负。')
    A('- `dSASA` 为 0.5*(SASA(B)+SASA(T)-SASA(B+T))，仅重原子；见第 2 节实现说明。')
    A('- 外部队列：ABG 排除 1 条 uncertain（448 条有效标签）；EGFR 的 `unknown`、PDBench 的 `not_measured`、Scorpion 的 `uncertain/not_tested` 仅从对应二分类端点中排除，原始分数行仍保留在分数表中。BindingGYM 无 KD，用 DMS 分数（原始 `higher_is_better`）及 Top-10% 端点。')
    A('- 4A 为开发集确定性扰动（0.5 Å PAE + 0.5 Å 坐标），与 STILL v6/v7 协议一致；外部 5,820 条仅 static。')
    A('')
    A('## 8. 冻结文件')
    A('')
    A('- `code/run_all_baselines.py`、`code/evaluate_baselines.py`、`code/baselines_core.py`、`code/build_manifest.py`、`code/smoke_check.py`、`code/make_baselines_report.py`、`code/freeze_baselines.py`、`code/correct_scores_v2.py`')
    A('- `scores/dev_static_baselines.csv`（5,350）、`scores/dev_4a_baselines.csv`（5,350）、`scores/external_5820_baselines.csv`（5,820）')
    A('- `metrics/baselines_summary_all_cohorts.csv`、`metrics/baselines_per_target_metrics.csv`、`metrics/baselines_quantitative_corr.csv`、`metrics/baselines_4a_robustness.csv`（含 summary/by_cohort 扩展）、`metrics/baselines_coverage_qa.csv`、`metrics/ranking_confidence_recomputed.csv`、`metrics/baselines_v1_v2_metric_diffs.csv`')
    A('- `meta/audit_evidence.json`（公式/并列/EGFR 方向核查的机器可读证据）')
    A('- `BASELINE_AUDIT_AND_CORRECTIONS.md`（v1→v2 审计证据与影响清单）、`CHANGELOG.md`')
    A('- `SHA256SUMS.txt`（全部冻结 CSV/脚本/报告）')
    A('')
    A('**冻结完成。** 后续评测不得修改本目录内任何文件。')
    rep = OUT / 'BASELINES_FROZEN_REPORT.md'
    rep.write_text('\n'.join(L), encoding='utf-8')
    print('wrote', rep, rep.stat().st_size, 'bytes')


if __name__ == '__main__':
    main()
