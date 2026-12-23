"""Build the STILL v2 candidate-run report from the computed tables."""
import json
from pathlib import Path
import numpy as np, pandas as pd

OUT = Path(r'D:\dsh\downloads\STILL_V2')
EXACT = Path(r'D:\dsh\downloads\STILL_HEAD_EXACT')
T = pd.read_csv(OUT / 'still_v2_all_metrics_long.csv')
R = pd.read_csv(OUT / 'still_v2_external_ranks.csv')
RD = pd.read_csv(OUT / 'still_v2_dev_ranks.csv')
SP = pd.read_csv(OUT / 'still_v2_dev_4a_spearman.csv')
DMS = pd.read_csv(OUT / 'still_v2_bindinggym_dms.csv')
KD = pd.read_csv(OUT / 'still_v2_external_kd_spearman.csv')
summary = json.loads((OUT / 'still_v2_summary.json').read_text(encoding='utf-8'))
priors = json.loads((EXACT / 'exact_head_priors.json').read_text(encoding='utf-8'))
COMP = pd.read_csv(EXACT / 'exact_head_external_composition.csv')
BASELINES = ['ipSAE_min', 'ipSAE_max', 'neg_min_pAE', 'neg_pAE_interaction', 'ipTM',
             'ranking_confidence', 'pDockQ2', 'pDockQ', 'interface_pLDDT', 'binder_pLDDT',
             'dSASA', 'interface_contacts_8A', 'interface_hbonds', 'neg_clash_count']


def md(headers, rows, aligns=None):
    if aligns is None:
        aligns = ['l'] * len(headers)
    sep = [':---' if a == 'l' else ('---:' if a == 'r' else ':---:') for a in aligns]
    out = ['| ' + ' | '.join(headers) + ' |', '|' + '|'.join(sep) + '|']
    for r in rows:
        out.append('| ' + ' | '.join(str(x) for x in r) + ' |')
    return '\n'.join(out)


def f4(x):
    return 'nan' if pd.isna(x) else f'{x:.4f}'


def f2(x):
    return 'nan' if pd.isna(x) else f'{x:.2f}'


def fi(x):
    if pd.isna(x):
        return 'nan'
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else f'{x:.1f}'


def fr(x):
    if pd.isna(x):
        return 'nan'
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else f'{x:.1f}'


# dev rows
dev_rows = []
for blk, label in [('static_ALL5', 'Dev static ALL5'), ('4A_ALL5', 'Dev 4A ALL5'),
                   ('Cao100', 'Cao<100nM'), ('std1043', 'std1043')]:
    for meth in ['STILL_v2', 'Psi0', 'STILL_Head']:
        r = T[(T.region == 'dev') & (T.block == blk) & (T.method == meth)].iloc[0]
        dev_rows.append([label, meth, fi(r.n_targets), fi(r.n_mixed), f4(r.AUPRC), f4(r.AUROC),
                         f2(r.Hits1), f2(r.Hits5), f2(r.Hits10), f4(r.EF10)])
    rd = RD[RD.cohort == blk].iloc[0]
    b = T[(T.region == 'dev') & (T.block == blk) & (T.method == rd.best_baseline_AUPRC)].iloc[0]
    dev_rows.append([label, 'best baseline AUPRC: ' + rd.best_baseline_AUPRC, fi(b.n_targets),
                     fi(b.n_mixed), f4(b.AUPRC), f4(b.AUROC), f2(b.Hits1), f2(b.Hits5),
                     f2(b.Hits10), f4(b.EF10)])
dev_table = md(['block', 'method', 'targets', 'mixed', 'AUPRC', 'AUROC', 'H1', 'H5', 'H10', 'EF10'],
               dev_rows, ['l', 'l'] + ['r'] * 8)

# external main comparison (selected methods) for ALL/NON_ABG/UNSEEN
ext_rows = []
for blk in ['ALL_EXTERNAL', 'NON_ABG_BINARY', 'UNSEEN_TARGET_BINARY']:
    for meth in ['STILL_v2', 'Psi0', 'STILL_Head', 'ranking_confidence', 'ipSAE_min', 'ipSAE_max', 'ipTM']:
        r = T[(T.region == 'external') & (T.block == blk) & (T.method == meth)].iloc[0]
        ext_rows.append([blk, meth, f4(r.AUPRC), f4(r.AUROC), f2(r.Hits1), f2(r.Hits5),
                         f2(r.Hits10), f4(r.EF10)])
ext_table = md(['slice', 'method', 'AUPRC', 'AUROC', 'H1', 'H5', 'H10', 'EF10'], ext_rows,
               ['l', 'l'] + ['r'] * 6)

# per-cohort ranks
counts = {'ALL_EXTERNAL': 4339, 'NON_ABG_BINARY': 3891, 'UNSEEN_TARGET_BINARY': 3177,
          'ABG': 448, 'BENCHBENCH': 2853, 'EGFR_R2': 378, 'PDBENCH': 14, 'SCORPION': 646,
          'ABG_HIGH100': 448}
coh_rows = []
for _, r in R.iterrows():
    coh_rows.append([r.cohort, fi(counts.get(r.cohort, np.nan)), fi(r.n_targets), fi(r.n_mixed),
                     f'{r.AUPRC:.4f} ({fr(r.rank_AUPRC)})',
                     f'{r.AUROC:.4f} ({fr(r.rank_AUROC)})',
                     f'{r.Hits10:.2f} ({fr(r.rank_Hits10)})',
                     f'{r.EF10:.4f} ({fr(r.rank_EF10)})',
                     f'{r.best_baseline_AUPRC} {r.best_baseline_AUPRC_value:.4f}',
                     f'{r.best_baseline_AUROC} {r.best_baseline_AUROC_value:.4f}'])
coh_table = md(['cohort', 'rows', 'targets', 'mixed', 'AUPRC (rank)', 'AUROC (rank)', 'H10 (rank)',
                'EF10 (rank)', 'best baseline AUPRC', 'best baseline AUROC'], coh_rows,
               ['l'] + ['r'] * 3 + ['c'] * 4 + ['l', 'l'])

# DMS table and ranks among baselines+STILL_v2
dms_rows = []
rank_methods = ['STILL_v2'] + BASELINES
for scope in ['pooled', 'top10_AUPRC']:
    d = DMS[DMS.scope == scope].copy()
    d = d[d.method.isin(rank_methods)]
    d['_r'] = d['spearman'].rank(ascending=False, method='average')
    for meth in ['STILL_v2', 'Psi0', 'STILL_Head', 'neg_min_pAE', 'ipSAE_min', 'ipSAE_max']:
        r = DMS[(DMS.scope == scope) & (DMS.method == meth)]
        if len(r) == 0:
            continue
        r = r.iloc[0]
        rk = DMS[(DMS.scope == scope) & (DMS.method == meth)]
        # rank among baselines+STILL_v2 (Psi0/STILLHead are comparators, not in rank)
        rr = d[d.method == meth]['_r']
        dms_rows.append([scope, meth, f4(r.spearman), fi(r.n),
                         fr(rr.iloc[0]) if len(rr) else 'n/a'])
dms_table = md(['scope', 'method', 'value', 'n', 'rank*'], dms_rows,
               ['l', 'l', 'r', 'r', 'r'])

# KD
kd_rows = []
for coh in ['ABG', 'BENCHBENCH', 'EGFR_R2', 'SCORPION']:
    for meth in ['STILL_v2', 'Psi0', 'STILL_Head']:
        r = KD[(KD.cohort == coh) & (KD.method == meth)].iloc[0]
        kd_rows.append([coh, meth, fi(r.n), f4(r.spearman)])
kd_table = md(['cohort', 'method', 'n', 'Spearman'], kd_rows, ['l', 'l', 'r', 'r'])

RPT = []
add = RPT.append
add('# STILL v2 候选跑分报告')
add('')
add('> 状态：**候选跑分，未冻结**（CANDIDATE_RUN_NOT_FROZEN）。  ')
add('> 日期：2026-12-18（Asia/Shanghai）。  ')
add('> 模型：STILL v2（`STILL_Head_v6P1` 双轴热力学极简版）。  ')
add('> 公式：`S_STILL_v2 = 0.75·Z0 + 0.25·(z_A+z_B)/2 − 0.5·tanh(n_bb/2)`。  ')
add('> 数据：dev+ABG 11,148；外部 5,820。基线：frozen_baselines **v2** 的 14 个 CPU 基线。  ')
add('> 每次评估均为 tie-aware 期望 Hits/EF；AUPRC/AUROC 为 mixed-target macro。')
add('')
add('## 0. 结论摘要')
add('')
add('- **外部主切片（ALL_EXTERNAL，4,339 条二分类有标签）**：STILL v2 的 AUPRC/AUROC/Hits@1/Hits@10/EF@10 = **0.3363 / 0.7125 / 18 / 96 / 3.233**。在 STILL v2 + 14 个 v2 基线中排名：AUPRC **2**、AUROC **1**、Hits@1 **1**、Hits@10 **1**、EF@10 **1**。**AUPRC 不是第 1**（ranking_confidence 0.336571 略高于 0.336324）。')
add('- **NON_ABG（3,891）**：AUPRC/AUROC/Hits@10/EF@10 = **0.2365 / 0.7514 / 57 / 4.470**；排名 **3 / 3 / 1 / 1**。')
add('- **target-unseen（3,177）**：**0.2227 / 0.7605 / 46 / 4.734**；排名 **4 / 5 / 1 / 1**。')
add('- **BindingGYM**：pooled Spearman **0.6462**（15 方法第 **2**，仅低于 neg_min_pAE 0.7072，且高于 Psi0 0.6404 / STILL-Head 0.6109）；top-10% AUPRC **0.2577**（15 方法第 **2**，neg_min_pAE 0.3235；Psi0 为 0.2686）。')
add('- **相对 STILL-Head 的外部提升是真实的；相对 Psi0 的结论更复杂**：ALL AUPRC 0.3363 vs STILL-Head 0.3177 / Psi0 0.3310；AUROC 0.7125 vs 0.7033 / 0.7071；Hits@10 96 vs 78 / 87；EF@10 3.233 vs 2.285 / 2.759。但 NON_ABG / UNSEEN / EGFR_R2 的 AUPRC 仍低于 Psi0（0.2365 vs 0.2386；0.2227 vs 0.2288；0.3637 vs 0.3690）。')
add('- **但仍有明确短板，不能说“无短板”**：Dev static/4A AUPRC 低于 Psi0 和 STILL-Head；dev static Hits@1 20（STILL-Head 26）；ABG binary 0.6233 低于 STILL-Head 0.6321 和 ipSAE_min 0.6322；ABG<100 0.4020 低于 STILL-Head 0.4265 和 Psi0 0.4385；std1043 AUPRC 0.5427 低于 STILL-Head 0.5576 和 Psi0 0.5701；4A Spearman 0.9896 低于 Psi0 0.9930。')
add('- 按用户要求，本次**只跑候选，不封存 SHA、不改定义、不做外部结果回头调参**。')
add('')
add('## 1. 定义与冻结常数（仅用于候选计算）')
add('')
add('公式：`S_STILL_v2(k) = 0.75·Z0(k) + 0.25·[z_A(k)+z_B(k)]/2 − 0.5·tanh(N_bb(k)/2)`。')
add('')
add('- `Z0`：`2·asinh` 标准化的 `Psi0`；`z_A`：`2·asinh` 标准化的 v6 `P1_trap`；`z_B`：`P3_smooth` 与 `M6` 按 0.75/0.25 并用 `r36` 相关归一；')
add('- 直接使用已冻结的 `exact_head_dev_scores.csv` / `exact_head_external_scores.csv` 中的 `Z0、z_A、z_B、n_bb`，**不重算任何特征**；')
add('- 不再使用 `F_phys`、`Zphys`、`x4`、`rho_sat`、`w_phys`、`n0` 以外的相态/软 AND 项；n_bb 仍为 −0.5·tanh(n_bb/2)。')
add('')
add('使用的 7 个先验常数（直接沿用 dev+ABG 冻结值）：')
add('')
add('| 常数 | 值 |')
add('|---|---:|')
for k in ['u_elec', 'u_kon', 'u_koff_smooth', 'P1_trap_v6', 'M6_elec_comp', 'Psi0', 'P3_smooth']:
    add(f'| `{k}` | {priors[k]:.17g} |')
add('')
add('被废弃的旧先验：`x4`、`F_phys`。')
add('')
add('## 2. Dev 对照（tie-aware）')
add('')
add(dev_table)
add('')
add('STILL v2 的 dev 排名（在 STILL v2 + 14 基线中）：static AUPRC 第 **4**、AUROC 第 **3**、Hits@10 第 **2**；4A AUPRC 第 **3**、AUROC 第 **3**、Hits@10 第 **2**。')
add('')
add('4A Spearman（跨 static/4A 的逐靶均值）：STILL v2 **0.989606**；Psi0 0.993030；STILL-Head 0.986000；ipSAE_min 0.990356；ipTM/ranking_confidence 1.000000；pDockQ2 0.997388。')
add('')
add('要点：STILL v2 在 dev 上换来了更好的 AUROC/Hits@10/EF@10 和 4A 稳定性（相对 STILL-Head），但 **AUPRC 和 Top-1 下降**，且没有超过 Psi0 的 AUPRC/4A Spearman。')
add('')
add('注意：dev 基线中 ipTM/ranking_confidence 在 AN/PB 没有 confidence 文件，只覆盖 CAO/WATSON/BENNETT（4A 表中显示 n_mixed=15）；它们的 AUPRC/AUROC 是较小靶点集上的 macro，不能与 STILL v2 的 45 靶 macro 直接比较。表中 STILL v2 / Psi0 / STILL-Head 是同一 45 靶、同一标签口径；15 方法 dev 排名也包含这两个部分覆盖基线，仅作参考。')
add('')
add('## 3. 外部 5,820（tie-aware；v2 基线）')
add('')
add(ext_table)
add('')
add('5,820 含 ABG 448 条与 dev 相同 design_id、25 个 target 名称在 dev 中出现（1,185 行），因此全量不是完全 blind；非 ABG 与 target-unseen 是更干净的子集。该限制与上一版报告一致。')
add('')
add('## 4. 每个 cohort（STILL v2 及 15 方法排名）')
add('')
add(coh_table)
add('')
add('括号内为 STILL v2 在 STILL v2 + 14 个 v2 基线中的排名（1=最好，并列取平均）。`best baseline` 是该 cohort 上对应指标最高的基线。')
add('')
add('## 5. BindingGYM 连续 DMS')
add('')
add(dms_table)
add('')
add('\\* rank 在 STILL v2 + 14 基线中计算；Psi0/STILL-Head 仅作对照显示，不进入排名。BindingGYM 只有 Bcl-xL、Mcl-1 两个 target。')
add('')
add('## 6. 定量 KD（补充）')
add('')
add(kd_table)
add('')
add('ABG/BENCHBENCH/EGFR_R2 为阳性内 KD（n=55/182/53），SCORPION 为全部可用 KD（n=82，阳性 17）。KD 上 STILL v2 没有一致超过 STILL-Head：ABG 0.0919 vs 0.1537，EGFR_R2 −0.0582 vs −0.0774，SCORPION 0.2419 vs 0.3243；BENCHBENCH 0.0936 vs 0.0891 略好。')
add('')
add('## 7. 短板汇总（需要你决定是否接受）')
add('')
add('1. **外部 AUPRC 不是第 1**：ALL_EXTERNAL 第 2（ranking_confidence 0.336571 vs 0.336324）；NON_ABG 第 3（ipSAE_max 0.2422、ranking_confidence 0.2386）；UNSEEN 第 4（ipSAE_max 0.2390、ranking_confidence 0.2371、ipTM 0.2256）。另外零阶 Psi0 的 NON_ABG/UNSEEN/EGFR_R2 AUPRC 仍高于 STILL v2（0.2386 vs 0.2365；0.2288 vs 0.2227；0.3690 vs 0.3637）。')
add('2. **Dev static/4A AUPRC 低于 STILL-Head 和 Psi0**；dev static Hits@1 20 < STILL-Head 26。')
add('3. **ABG binary 与 ABG<100 退化**：ABG binary AUPRC 0.6233（STILL-Head 0.6321）；ABG<100 AUPRC 0.4020（STILL-Head 0.4265、Psi0 0.4385）。')
add('4. **std1043 AUPRC 0.5427 < STILL-Head 0.5576 < Psi0 0.5701**；Cao<100 AUPRC 0.3138 > STILL-Head 0.2783 但 < Psi0 0.3590。')
add('5. **4A Spearman 0.9896 低于 Psi0 0.9930 和 ipSAE_min 0.9904**；高于 STILL-Head 0.9860。')
add('6. **AUPRC 强项不稳定**：BENCHBENCH、EGFR_R2 的 AUPRC 第 1；PDBENCH 第 7.5、SCORPION 第 6、ABG 第 4、ABG<100 第 9。')
add('7. 外部 n_bb>0 只有 5 行，`c1_nobb` 在外部与 STILL v2 几乎相同；去掉 n_bb 不能解决上述 AUPRC 短板。')
add('')
add('## 8. 结论')
add('')
add('STILL v2（你给出的 c1_withM6）在外部**头部指标**（AUROC、Hits@1/5/10、EF@10、BindingGYM pooled）和 BENCHBENCH 上强于 STILL-Head，并在 ALL AUPRC 上强于 Psi0；但 **NON_ABG/UNSEEN/EGFR_R2 的 AUPRC、ABG、ABG<100、std1043、Cao<100、4A Spearman、BindingGYM top-10%** 仍低于 Psi0 或 STILL-Head。按你“确认无短板后封存”的标准，**目前不建议直接封存**；需要你确认这些 trade-off 是否可接受，或者决定是否把 Psi0/另一种加权作为下一版候选。')
add('')
add('## 9. 文件')
add('')
add('- `still_v2_dev_scores.csv`、`still_v2_external_scores.csv`（只追加 STILL v2 列，便于复核）；')
add('- `still_v2_all_metrics_long.csv`（dev+external 全方法长表）；')
add('- `still_v2_external_ranks.csv`、`still_v2_dev_ranks.csv`；')
add('- `still_v2_dev_4a_spearman.csv`；')
add('- `still_v2_bindinggym_dms.csv`；')
add('- `still_v2_external_kd_spearman.csv`；')
add('- `still_v2_summary.json`；')
add('- `code/`（`run_still_v2.py`、`make_still_v2_report.py`、`evaluate_exact_head_frozen.py` 副本）；')
add('- `STILL_V2_CANDIDATE_SPEC.json`（候选定义与 7 个先验；status=CANDIDATE_RUN_NOT_FROZEN）。')
add('')
add('本候选**未写入任何冻结目录，未生成 SHA256SUMS**；可复用 `STILL_HEAD_EXACT` 的既有特征与 7 个先验。')

(OUT / 'STILL_V2_RUN_REPORT.md').write_text('\n'.join(RPT) + '\n', encoding='utf-8')
print('wrote', OUT / 'STILL_V2_RUN_REPORT.md')
