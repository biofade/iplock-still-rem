# -*- coding: utf-8 -*-
"""Assemble IL6R_POSTMORTEM_DIAGNOSIS_REPORT.md from the archived result tables."""
import math
from pathlib import Path
import numpy as np
import pandas as pd

EXP = Path(r"D:\dsh\downloads\paper3_supplement_experiments\exp5_il6r_postmortem")
RES = EXP / "results"
M = pd.read_csv(RES / "il6r_96_master_table.csv", encoding="utf-8-sig")
Q = pd.read_csv(RES / "external_boltz2_reference_quantiles.csv")
T = pd.read_csv(RES / "subgroup_vs_external_reference_tests.csv")
S8 = pd.read_csv(RES / "etiology_summary_by_batch.csv")
POOL = pd.read_csv(RES / "pool_distortion_v2_vs_rem.csv")
H = pd.read_csv(RES / "high_iptm_false_positive_cards.csv", encoding="utf-8-sig")
E14 = pd.read_csv(RES / "batch2_expressed14_diagnostic.csv", encoding="utf-8-sig")
EXPR = pd.read_csv(RES / "batch2_expression_orthogonality.csv")
WASTE = pd.read_csv(RES / "batch2_top10_budget_waste.csv")
GATE = pd.read_csv(RES / "batch2_expression_gate_summary.csv").iloc[0]
DDG = pd.read_csv(RES / "ddg_rank_audit_batch1.csv")
H2 = pd.read_csv(RES / "high_iptm_and_miniprotein_vs_external_tests.csv")
AUD = pd.read_csv(RES / "il6r_epitope_glycan_stalk_audit.csv", encoding="utf-8-sig")
CLU = pd.read_csv(RES / "epitope_cluster_summary.csv")
FIG7 = pd.read_csv(RES / "fig_data_7axis_reference_band.csv")
KDB = pd.read_csv(RES / "batch2_kd_blank_cards.csv", encoding="utf-8-sig")
GB = pd.read_csv(RES / "batch2_expressed_group_summary.csv")
INT = pd.read_csv(RES / "il6r_96_integrity.csv")

lines = []
def add(s=""):
    lines.append(s)

def table(headers, rows):
    lines.append("| " + " | ".join(str(x) for x in headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines.append("")

def f3(x):
    try:
        if pd.isna(x): return "NA"
        return f"{float(x):.3f}"
    except Exception:
        return str(x)

def f2(x):
    try:
        if pd.isna(x): return "NA"
        return f"{float(x):.2f}"
    except Exception:
        return str(x)

def nfrac(n, d):
    return f"{int(n)}/{int(d)} ({100.0*int(n)/int(d):.1f}%)"

def star(p):
    if pd.isna(p): return ""
    return "***" if p < 1e-3 else ("**" if p < 1e-2 else ("*" if p < 5e-2 else ""))

def q(subset, label, metric, stat):
    d = Q[(Q.subset == subset) & (Q.label == label) & (Q.metric == metric)]
    return float(d[stat].iloc[0]) if len(d) else np.nan

def group_mask(name):
    if name == "Batch1_VHH":
        return (M.batch == "batch1") & (M.binder_class == "VHH")
    if name == "Batch1_MiniProtein":
        return (M.batch == "batch1") & (M.binder_class == "miniprotein")
    if name == "Batch2_VHH_all":
        return M.batch == "batch2"
    if name == "Batch2_VHH_expr":
        return (M.batch == "batch2") & (M.expressed_bool == True)
    if name == "High_iPTM_ZeroHit":
        return M.high_iptm_zero_hit == True
    raise ValueError(name)

# ---------------- header / executive summary ----------------
add("# IL6R 96 条 de novo binder 真实 SPR 低命中战役的事后病因诊断报告")
add()
add("**日期**：2026-12-19（Asia/Shanghai）  ")
add("**对象**：人源 IL-6R（UniProt P08887，胞外域 20–355，336 aa）的 96 条 Boltz-2 共折叠复合物  ")
add("**定位**：Paper 3（ipLock + STILL v2.0 + STILL-REM）真实湿实验低命中战役的 Post-mortem Etiology Diagnosis  ")
add("**红线执行**：ipLock、STILL v2.0、STILL-REM 与所有物理常数为冻结实现；本报告未拟合、未调任何权重或阈值。")
add()
add("## 摘要")
add()
add(f"- **数据完整性**：96/96 条 CIF、PAE、pLDDT、confidence 全部存在，Chain A=binder、Chain B=IL6R 20–355，残基编号 1–336（UniProt = k+19），完整性核验通过。")
add(f"- **绝对体检**：四组（Batch1 VHH 30、Batch1 MiniProtein 18、Batch2 VHH 48、Batch2 已表达 14）相对外部 UNSEEN_TARGET TP（223 条）在 ipLock/STILL-REM/S_hot/S_harm/ipSAE_min/ipTM 上均显著偏低（Cliff's delta 约 -0.67 至 -0.86，BH 后 p 多小于 1e-5）。这不是“接近真阳性”的候选池。")
add("- **池内定标失真**：在全部 KD=0 的 Batch1 中，STILL v2.0 的池内 median/MAD 标准化仍把 **12/48（25.0%）** 的失败设计抬到 `STILL_v2 > 0`（`Z0 > 0` 12/48、`zA > 0` 12/48、`zB > 0` 16/48）；Batch1 VHH30 与 MiniProtein18 的 `STILL_v2 > 0` 比例分别为 **12/30（40.0%）** 与 **9/18（50.0%）**。同一批失败设计在单复合物 ipLock/STILL-REM 上 **100%** 低于外部 UNSEEN_TP P50、**91.7%**（44/48）低于 P25。")
add("- **高 iPTM 假阳性**：KD=0 且 iPTM≥0.75 的 15 条候选并非单一机制：4 条 Batch1 MiniProtein（Prot14/Prot7/Prot17/Prot1）为强酸、低芳香、表达门控高风险；6/15 距 N-糖基化位点 <8 Å；0/15 落在 C 端 stalk；15/15 至少一根介观化学轴为负。高 iPTM 组相对外部 TP 的双向不对称更大（iptm_asym 中位 0.218 vs 0.057），S_hot/S_harm/S_pre/ipLock/STILL-REM 显著更低，但 S_spec 不低。")
add("- **ddG 选单审计**：Batch1 VHH 内 `ddg_rank` 与 ipTM/ipSAE_min/ipLock 呈正相关（rho=0.457/0.519/0.382），即 ddG 排名更靠前（数值更小）的候选，共折叠锁定分数反而更低；MiniProtein 内无显著相关。")
add("- **过载极性假说的真实结论**：Batch1 MiniProtein 整体在 `n_unsat_buried_polar/charged` 上**低于**外部 TP（中位 4 vs 15、1 vs 9），不支持“全组过度极性堆积”叙事；只有 Prot1/Prot14 等个体呈现高未满足极性原子与高 H-bond/盐桥。")
add("- **表达正交性**：Batch2 的 net_q 与 pI 对表达成功的 AUROC 约 0.87；所有结构打分预测表达成功的 AUROC 仅 0.43–0.57（均不显著）。无门控时 Top10 预算 7/10 浪费在未表达候选；串联门控（net_q≥+2.0 & pI≥8.65）后 Top10 有效表达率由 30% 升至 80%。但需如实指出：`pI<8.65` 的 20 条全部未表达（0/20）；联合门控有 5/37 漏报（已表达）和 2/11 误报（未表达）。")
add("- **仅有 2 条弱阳性**：b2_29（120.56 μM，总排名 30）与 b2_15（548.81 μM，总排名 87）短板不同；b2_15 的低排名可能叠加单 seed 采样噪声与弱亲和力效应，本报告不报告 IL6R 结合 AUROC/AUPRC 显著性。")
add("- **病因分类覆盖**：使用任务规定的宽规则，96/96 至少命中 E1–E4 一类；E5 残余未解释 = 0。E3（以 z<0 为绝对阈值）因外部 TP 的 z_dewet 中位本身为负（-0.460）而过宽；严格 `z < UNSEEN_TP P25` 仍命中 80–89%，提示规则需在下一版收窄为分位点阈值。")
add()
add("## 1. 数据定位、结构与编号核对")
add()
add(f"- 共折叠目录：`D:\\dsh\\downloads\\IL6R_cofold_2026-12-19`")
add(f"- 原始湿实验表：`C:\\Users\\KELE\\Desktop\\第一批+第二批96条denovo binder SPR KD 2026-12-19.xlsx`")
add(f"- 主基准目录/源码：`D:\\dsh\\downloads\\STILL_REM`、`D:\\dsh\\downloads\\STILL_HEAD_EXACT`、`D:\\dsh\\work\\paper_bundle`、`D:\\dsh\\downloads\\STILL_V6`")
add(f"- 独立先验：`D:\\dsh\\downloads\\paper3_supplement_experiments\\exp1_still_rem_final\\results\\p0_independent_surface.csv`（主先验）；`p0_target_surface.csv` 不用于本次主结果；`p0_uniform` 为敏感性。")
add(f"- 原始 Excel SHA-256：`368805a414a8b8b17726c3a4fa51f58d95fb884308ef60f614094280cf344735`（同时写入 `00_LOCATION_AND_NUMBERING_CHECK.md`）")
add(f"- 共折叠 manifest SHA-256：`77d001d43a2bc8d4977bce8cdb31531ae78c44a88cde7ddd66d9fba2ffe7b478`")
add(f"- 96 条完整性核验：`{int(INT['chainA_match'].sum())}/96` Chain A 匹配、`{int(INT['chainB_match'].sum())}/96` Chain B 匹配、`{int(INT['pae_shape_ok'].sum())}/96` PAE 形状正确、`{int(INT['plddt_len_ok'].sum())}/96` pLDDT 长度正确。")
add("- Chain B 残基号 1–336 对应 UniProt P08887 20–355；1→20，336→355。")
add("- PDB 参考：1N26（IL6R 胞外域，20–344）、8D82（IL-6 信号复合物，IL6R 20–331 + 标签）、1P9M、8J6F（tocilizumab）、8IOW（sarilumab）、5FUC（VHH6 跨 IL6/IL6R 界面）。")
add()
add("### 1.1 冻结实现复现核验")
add("- 随机抽取 8 条外部 Boltz-2 基准复合物，重新计算 S_bt/S_tb/S_harm/S_hot/S_spec/Psi0/P1_trap_v6/x4/n_bb/M6_elec_comp/ipSAE/pDockQ/pDockQ2/dSASA 与 STILL-REM 分量，得到 **mismatch NONE**；STILL-REM 与已冻结分数逐位一致（日志见 `results/feature_reproduction_validation.txt`）。")
add("- 对 ABG|PD-L1 完整 target group（112 条）重新运行 exact-head STILL v2.0 标准化：S_bt/S_tb/S_harm/S_hot/S_spec/Psi0/Z0/z_A/z_B/n_bb/STILL_v2 的 max abs diff 均为 **0.0**（`results/exact_head_reproduction_validation.txt`）。")
add()
add("### 1.2 96 条组成与 KD 状态")
add()

def cnt(mask, col, val):
    return int(((mask) & (M[col] == val)).sum())

rows = []
for name in ["Batch1_VHH", "Batch1_MiniProtein", "Batch2_VHH_all", "Batch2_VHH_expr"]:
    mk = group_mask(name); n = int(mk.sum())
    rows.append([name, n, cnt(mk, "kd_status", "zero"), cnt(mk, "kd_status", "positive"),
                 cnt(mk, "kd_status", "blank"), int((mk & (M.expressed_bool == True)).sum()),
                 int((mk & (M.expressed_bool == False)).sum())])
table(["子群", "n", "KD=0", "KD>0", "KD 空", "表达成功", "表达失败"], rows)
add("说明：Batch1 原始表未提供表达标注；Batch2 48 条中 14 条表达成功、34 条未表达。Batch1 的 KD=0 需按“无有效 KD/未给出有效 KD”理解，不能直接等同于已表达且无结合。")
add()
add("## 2. 方法与验证边界")
add()
add("- **ipLock** = mean[ln(S_harm+0.05), ln(S_hot+0.05), ln(S_spec+0.05)]。")
add("- **STILL-REM** = S_loc + 0.05·z_chem_mean − 0.10·tanh(n_bb/2)，z_chem_mean = mean[g(z_REM), g(z_elec), g(z_dewet)]，g(z)=2·asinh(z/2)。")
add("- **STILL v2.0** = 0.75·Z0 + 0.25·(z_A+z_B)/2 − 0.50·tanh(n_bb/2)。Z0/z_A/z_B 按 exact-head 的池内 S_ref 和发明者冻结 priors 计算；本报告按任务要求分别对 all96、b1_all48、b1_vhh30、b1_mini18、b2_vhh48 五个池重算。")
add("- **外部参照**：主基准 5,820 条 Boltz-2 external；ALL_EXTERNAL = 5 个二值 external cohort（4,339 条带标签 = 310 TP + 4,029 TN）；UNSEEN_TARGET = 其中 target 不在 dev 的 3,498 条带标签（223 TP + 3,275 TN）。STILL-REM 外部分数本次用同一独立 p0 重新计算（5,820/5,820 成功，0 失败）；STILL v2.0/ipLock/7 轴与主基准冻结相同。")
add("- **分级阈值**：所有“低于外部 TP P25/P10”均指 UNSEEN_TARGET TP 分布；4 轴定位与 3 轴化学的具体阈值来自 `external_boltz2_reference_quantiles.csv`。")
add("- **细粒度定义**：n_unsat_buried_polar/charged 以 STILL-REM z_dewet 的界面参与概率 tilde>0.25 且 H-bond 满足度 s<0.50 统计（另附 tilde>0.5 的 t05 版本）；界面盐桥为跨链 Arg/Lys 正电原子–Asp/Glu 负电原子 <4.0 Å 的残基对与原子对；glyco 距离为 binder 重原子到 IL6R Asn ND2/CG（缺失时 fallback CA）的最小欧氏距离。")
add("- **不报告**：IL6R 结合 AUROC/AUPRC/Hits@k——全集仅 2 条弱阳性，任何显著性主张都会误导；本报告的统计单位是绝对外部参照的分布位置与效应量。")
add()
add("## 3. Module 2：外部 Boltz-2 绝对参照与池内定标失真")
add()
add("### 3.1 外部 Boltz-2 UNSEEN_TARGET TP/TN 分位数")
add()
metrics = ["ipLock", "S_STILL_REM", "S_hot", "S_harm", "S_spec", "S_pre", "z_REM", "z_elec", "z_dewet", "ipSAE_min", "ipTM"]
rows = []
for m in metrics:
    rows.append([m, f2(q("UNSEEN_TARGET", "TP", m, "p25")), f2(q("UNSEEN_TARGET", "TP", m, "p50")),
                 f2(q("UNSEEN_TARGET", "TP", m, "p75")), f2(q("UNSEEN_TARGET", "TN", m, "p25")),
                 f2(q("UNSEEN_TARGET", "TN", m, "p50")), f2(q("UNSEEN_TARGET", "TN", m, "p75"))])
table(["metric", "TP P25", "TP P50", "TP P75", "TN P25", "TN P50", "TN P75"], rows)
add("完整 P10/P25/P50/P75/P90、ALL_EXTERNAL 与 UNSEEN_TARGET 两组见 `external_boltz2_reference_quantiles.csv`；96 条逐条经验百分位见 `il6r_96_master_table.csv` 的 `pct_vs_*` 列。")
add()
add("### 3.2 四子群 vs UNSEEN_TARGET TP 的绝对物理短板")
add()
sig_metrics = ["ipLock", "S_STILL_REM", "S_hot", "S_harm", "S_spec", "S_pre", "z_REM", "z_elec", "z_dewet", "ipSAE_min", "ipTM"]
rows = []
for sg in ["Batch1_VHH", "Batch1_MiniProtein", "Batch2_VHH_all", "Batch2_VHH_expr"]:
    rr = [sg]
    for m in sig_metrics:
        d = T[(T.subgroup == sg) & (T.reference == "UNSEEN_TP") & (T.metric == m)]
        if len(d):
            rr.append(f"{float(d.cliffs_delta.iloc[0]):.2f}{star(float(d.p_bh.iloc[0]))}")
        else:
            rr.append("NA")
    rows.append(rr)
table(["子群"] + sig_metrics, rows)
add("表中数字为 Cliff's delta（子群 vs UNSEEN_TP），* p_BH<0.05，**<0.01，***<0.001。Batch1 VHH 的 z_dewet、z_elec 并未显著低于 TP；Batch2 全池的 z_dewet 也未达显著。定位类轴（S_hot/S_harm）与 ipLock/STILL-REM 是共同主短板，介观 3 轴并非在所有子群都显著亏。完整表（含 TN 对照与未展示的指标）见 `subgroup_vs_external_reference_tests.csv`。")
add()
add("### 3.3 池内标准化失真（STILL v2 vs ipLock/STILL-REM）")
add()
rows = []
for _, r in POOL.iterrows():
    rows.append([r["pool"], int(r["n"]),
                 nfrac(int(r[f"n_STILL_v2_gt0"]), int(r["n"])),
                 nfrac(int(r[f"n_Z0_gt0"]), int(r["n"])),
                 nfrac(int(r[f"n_z_A_gt0"]), int(r["n"])),
                 nfrac(int(r[f"n_z_B_gt0"]), int(r["n"])),
                 nfrac(int(r[f"n_ipLock_lt_TP_p50"]), int(r["n"])),
                 nfrac(int(r[f"n_S_STILL_REM_lt_TP_p50"]), int(r["n"])),
                 nfrac(int(r[f"n_ipLock_lt_TP_p25"]), int(r["n"])),
                 nfrac(int(r[f"n_any_3d_chem_axis_neg"]), int(r["n"])),
                 nfrac(int(r[f"n_any_3d_chem_axis_lt_TP_p25"]), int(r["n"]))])
table(["池", "n", "STILL_v2>0", "Z0>0", "zA>0", "zB>0", "ipLock<TP P50", "STILL-REM<TP P50", "ipLock<TP P25", "任一3D轴<0", "任一3D轴<TP P25"], rows)
add("Batch1 全部 48 条的 STILL_v2 中位数为 -1.547，但仍有 12 条 >0；VHH30 与 MiniProtein18 的池内中位 zB 分别为 -0.020 与 -0.089，而 zB>0 的比例为 50%。这与单复合物 STILL-REM/ipLock 对同一批设计 100% 低于外部 TP P50 形成直接矛盾，说明“池内相对拉高”可制造正向假象。")
add("先验敏感性：本报告的 96 条主分数使用独立 SCOPe p0；若换成 p0_uniform，`S_STILL_REM` 与主分数的 Spearman=0.9996、Pearson=0.99995、最大绝对差 0.0217，96 条正负号无变化，结论对 p0 选择稳健。")
add()
add("## 4. Module 3：高 iPTM 零命中假阳性的显微解剖")
add()
add("定义：`KD=0 且 iPTM≥0.75`，共 **15 条**（含任务指定 Batch1 Top-4 MiniProtein）。完整病理卡见 `high_iptm_false_positive_cards.csv`。")
add()
add("### 4.1 Top-4 MiniProtein 与全部高 iPTM 零命中（核心轴）")
add()
rows = []
for _, r in H.iterrows():
    rows.append([r["job_id"], r["binder_class"], f3(r["ipTM"]), f3(r["ipLock"]),
                 f3(r["S_STILL_REM"]), f3(r["STILL_v2_all96"]), f3(r["S_hot"]), f3(r["S_harm"]),
                 f3(r["S_spec"]), f3(r["S_pre"]), f3(r["z_REM"]), f3(r["z_elec"]), f3(r["z_dewet"])])
table(["job_id", "class", "ipTM", "ipLock", "STILL-REM", "STILL_v2", "S_hot", "S_harm", "S_spec", "S_pre", "z_REM", "z_elec", "z_dewet"], rows)
add("### 4.2 同一 15 条的结构/化学/表位/糖基化侧写")
add()
rows = []
for _, r in H.iterrows():
    rows.append([r["job_id"], int(r["n_unsat_buried_polar"]), int(r["n_unsat_buried_charged"]),
                 int(r["interface_hbonds_galatea"]), int(r["interface_salt_bridges_galatea"]),
                 f2(r["min_glyco_dist"]), f3(r["stalk_frac_res_gt331"]), f2(r["frac_contacts_in_IL6_site"]),
                 int(r["epitope_cluster"]), bool(r["E1_Expression_Scaffold_Risk"]),
                 bool(r["E2_Localization_Deficit"]), bool(r["E3_Mesoscopic_Chemistry_Dewetting"]),
                 bool(r["E4_Structural_Context_Epitope"])])
table(["job_id", "未满足极性原子", "未满足带电原子", "H-bond(galatea)", "盐桥(galatea)", "最近糖基化Å", "stalk>331占比", "IL6表位重叠", "簇", "E1", "E2", "E3", "E4"], rows)
add("")
add("**Top-4 MiniProtein 的个案结论（不预设剧本）**：")
add("- **b1_Prot14**（iPTM 0.940，ipLock -0.104，STILL-REM -0.120）：ipLock/STILL-REM 已接近外部 TP 中位，未被 E2 定位门捕获；明确短板是 `z_REM=-0.094`、`z_dewet=-1.421`（均低于 TP P25），未满足埋藏极性/带电原子 27/15，且 pI=5.52、net_q=-2.40，强酸低芳香，E1 表达风险成立。")
add("- **b1_Prot7**（0.917，-0.222，-0.154）：ipLock 接近 TP P25，未触发 E2；`z_dewet=-1.001`（<TP P25）是化学短板；pI=4.15、net_q=-10.43；IL6 表位重叠仅 6.25%，更偏非 IL6 面；糖基化距离 25.3 Å、stalk 0。")
add("- **b1_Prot17**（0.901，-0.197，-0.181）：未触发 E2；`z_REM=0.033`（<TP P25）是主要化学短板；未满足极性/带电仅 9/3，不支持“过载极性”假说；pI=5.15、net_q=-3.75；H-bond 13/盐桥 13 主要来自高盐桥界面而非高未满足极性。")
add("- **b1_Prot1**（0.886，-0.228，-0.183）：未触发 E2；`z_dewet=-0.704`（>-0.834，严格 P25 规则不报警），但未满足极性/带电高达 25/14、H-bond 22/盐桥 11；pI=4.59、net_q=-8.73。其“高极性堆积”特征明显，但 z_dewet 的绝对分位并未低于外部 TP P25，提示单帧 z_dewet 对特定极性簇的捕捉不稳定。")
add("- 总体：Top4 的 **E1（强酸低芳香/表达门控）全部成立**；只有 2/4（Prot14/Prot7）在 z_dewet 上严格低于 TP P25，Prot17 亏在 z_REM，Prot1 的过度极性未转化为 z_dewet 的 P25 告警。不能用一个统一的“去溶剂化崩盘”解释四条。")
add()
add("### 4.3 ddG 排名与共折叠锁定是否脱节")
add()
rows = []
for m in ["ipTM", "ipSAE_min", "ipLock", "S_STILL_REM", "STILL_v2_all96", "S_hot", "S_harm", "S_spec", "S_pre", "z_REM", "z_elec", "z_dewet"]:
    v = DDG[DDG.metric == m]
    a = v[v.group == "Batch1_VHH30"]; b = v[v.group == "Batch1_MiniProtein18"]
    rows.append([m,
                 f"{float(a.spearman_rho.iloc[0]):.3f}{star(float(a.p_value.iloc[0]))}" if len(a) else "NA",
                 f"{float(b.spearman_rho.iloc[0]):.3f}{star(float(b.p_value.iloc[0]))}" if len(b) else "NA"])
table(["metric", "Batch1 VHH30 rho(ddg_rank)", "Batch1 MiniProtein18 rho(ddg_rank)"], rows)
add("ddG rank 数值越小代表原始选单越靠前。VHH30 中 ddG rank 与 ipTM/ipSAE_min/ipLock/STILL_v2 呈正相关（rho 0.36–0.52），即“更好的 ddG 选单”对应更低的共折叠锁定分数；MiniProtein 无显著相关。结论是 ddG 选单与共折叠锁定在 VHH 内脱节，而非“ddG 更优则锁定更强”。")
add()
add("### 4.4 高 iPTM 零命中 vs 外部 UNSEEN_TARGET TP")
add()
rows = []
sel = ["iptm_asym", "S_bt_minus_S_tb", "S_hot", "S_harm", "S_spec", "S_pre", "ipLock", "S_STILL_REM",
       "z_REM", "z_elec", "z_dewet", "n_unsat_buried_polar", "n_unsat_buried_charged", "n_buried_polar",
       "wrap_hbond_term", "n_interface_salt_bridges_res_pairs", "interface_hbonds"]
for m in sel:
    d = H2[(H2.group == "High_iPTM_ZeroHit") & (H2.metric == m)]
    if len(d):
        x = d.iloc[0]
        rows.append([m, f3(x.group_median), f3(x.ref_median), f"{float(x.cliffs_delta):.2f}{star(float(x.p_bh))}", f"{float(x.mannwhitney_p):.2g}"])
table(["metric", "高iPTM组中位", "UNSEEN TP中位", "Cliff's δ", "MWU p"], rows)
add("高 iPTM 组相对外部 TP 的关键差异：双向不对称度更高（iptm_asym 中位 0.218 vs 0.057；S_bt−S_tb 0.011 vs -0.034）；S_hot/S_harm/S_pre 与 ipLock/STILL-REM 显著更低；S_spec 不低；z_REM 与 z_dewet 更低；埋藏极性与 wrap H-bond 更低。ipLock/STILL-REM 确实能整体识别被 iPTM 掩盖的低协同/单边锁定，但 Top4 MiniProtein 中的部分个案（Prot1/Prot17）并不在定位门内。")
add()
add("### 4.5 Batch1 MiniProtein 与外部 TP 的化学轴差距（检验去溶剂化假说）")
add()
sel2 = ["S_hot", "S_harm", "S_spec", "S_pre", "ipLock", "S_STILL_REM", "z_REM", "z_elec", "z_dewet",
        "n_unsat_buried_polar", "n_unsat_buried_charged", "n_buried_polar", "wrap_hbond_term", "interface_hbonds"]
rows = []
for m in sel2:
    d = H2[(H2.group == "Batch1_MiniProtein") & (H2.metric == m)]
    if len(d):
        x = d.iloc[0]
        rows.append([m, f3(x.group_median), f3(x.ref_median), f"{float(x.cliffs_delta):.2f}{star(float(x.p_bh))}", f"{float(x.mannwhitney_p):.2g}"])
table(["metric", "MiniProtein中位", "UNSEEN TP中位", "Cliff's δ", "MWU p"], rows)
add("**定量结论**：MiniProtein 全组在未满足埋藏极性/带电原子数上低于外部 TP（4 vs 15、1 vs 9），z_dewet 差异不显著（中位 -0.523 vs -0.460），因此“过度极性堆积骗过 ddG/iPTM 却因去溶剂化崩盘”在**全组层面不成立**。但 Prot1/Prot14 个体确有高未满足极性（25/14、27/15）和高 H-bond/盐桥，提示需要的是“个体/界面簇级别”而非组级别叙事。")
add()
add("### 4.6 结构域、C 端 stalk、N-糖基化与表位聚类")
add()
add(f"- **结构域**：D1 20–112、D2 113–215、D3 216–320、stalk 321–355；96 条中至少 1 个 IL6 已知界面残基接触的候选 {int((M.frac_contacts_in_IL6_site>0).sum())}/96，至少 1 个 gp130 界面残基接触的候选 {int((M.frac_contacts_in_gp130_site>0).sum())}/96。")
add(f"- **C 端 stalk**：仅 {int((M.stalk_frac_res_gt331>=0.2).sum())}/96 条在 >331 的接触残基占比 ≥20%（`b1_Prot2`，48.6%，最近糖基化 N350 距离 3.43 Å；其 z_REM=-0.625 偏低，但 z_dewet=-0.137 并不低）；高 iPTM 零命中组中 **0/15** 命中 stalk 规则。stalk 不是本次战役的主要系统性陷阱。")
add(f"- **N-糖基化**：经典 N-X-[S/T] 扫描得到 Asn55/93/221/245/350，与 UniProt 注释完全一致。min distance <6 Å（直接重度冲突）{int(M.glyco_conflict_lt6.sum())}/96；<8 Å {int(M.glyco_occlusion_lt8.sum())}/96；<10 Å {int(M.glyco_occlusion_lt10.sum())}/96。高 iPTM 零命中组中 <8 Å 的为 {int(((M.high_iptm_zero_hit==True)&(M.glyco_occlusion_lt8==True)).sum())}/15，包括 b1_Ab30（3.01 Å）、b1_Ab15（4.98 Å）、b1_Prot12（5.27 Å）、b1_Ab16（5.95 Å）、b1_Ab24（6.61 Å）、b1_Ab27（6.96 Å）。Top4 MiniProtein 的最近糖基化距离为 11.9–25.3 Å，糖基化不是它们的陷阱。")
add(f"- **表位聚类**：按 <4.5 Å 接触残基集合的 Jaccard 距离、average linkage、阈值 0.5 得到 {int(M.epitope_cluster.nunique())} 个簇。最大的簇 8 含 53 条、包含 7/15 高 iPTM 零命中（中位 IL6 界面重叠 73.3%）；簇 11（3 条，中位 IL6 重叠 6.7%）包含 Prot7/Prot9/Prot18 中的 2 条高 iPTM；簇 12（2 条）包含 Prot1/Prot17。高 iPTM 假阳性并非集中在单一非功能表位：它们一部分落在 IL6 面（簇 8），一部分落在非 IL6 面（簇 11），一部分在中间表位（簇 12）。")
add()
# cluster table with high iptm >0 + median IL6 overlap
cl_med = M.groupby("epitope_cluster")["frac_contacts_in_IL6_site"].median().to_dict()
rows = []
for _, r in CLU[CLU.n_high_iptm_zero_hit > 0].sort_values("n_high_iptm_zero_hit", ascending=False).iterrows():
    rows.append([int(r.epitope_cluster), int(r.n), int(r.n_high_iptm_zero_hit), f3(r.median_ipTM),
                 f3(r.median_ipLock), f3(r.median_STILL_REM), f2(r.median_min_glyco_dist),
                 f2(cl_med.get(r.epitope_cluster, np.nan))])
table(["簇", "n", "高iPTM零命中", "中位ipTM", "中位ipLock", "中位STILL-REM", "中位最近糖基化Å", "中位IL6界面重叠"], rows)
add("完整 96×96 Jaccard 矩阵见 `epitope_jaccard_matrix.csv`，簇汇总见 `epitope_cluster_summary.csv`。")
add()
add("## 5. Module 4：表达门控正交性与 14 条已表达样本")
add()
add("### 5.1 表达可生产性 vs 结构打分（Batch2, N=48）")
add()
rows = []
for _, r in EXPR.iterrows():
    p = r["mannwhitney_p"] if pd.notna(r["mannwhitney_p"]) else r["fisher_p"]
    pname = "MWU" if pd.notna(r["mannwhitney_p"]) else "Fisher"
    rows.append([r["feature"], r["feature_type"], f3(r["AUROC"]), f"{float(p):.3g} ({pname})",
                 f3(r["mean_expr"]), f3(r["mean_nonexpr"])])
table(["feature", "type", "AUROC", "p", "mean(expr)", "mean(nonexpr)"], rows)
add(f"表达门控实证：pI<8.65 为 **{int(((M.batch=='batch2') & (M.pI<8.65)).sum())}/48** 候选，其中表达成功 **0/20**；net_q<2.0 为 **{int(((M.batch=='batch2') & (M['net_q_pH7.4']<2)).sum())}/48**，其中表达成功 **5/37**。联合门控（net_q≥+2.0 & pI≥8.65）：通过 {int(GATE.gate_pass)} 条（表达 {int(GATE.gate_pass_expr)}、未表达 {int(GATE.gate_pass_nonexpr)}），未通过 {int(GATE.n-GATE.gate_pass)} 条（表达 {int(GATE.gate_fail_expr)}、未表达 {int(GATE.gate_fail_nonexpr)}）；Fisher p={float(GATE.fisher_p):.2e}，OR={float(GATE.odds_ratio):.1f}。因此 `pI<8.65` 的 0/20 是强证据，但联合门控仍有 5 条已表达漏网，不能作为硬性“零表达”阈值。")
add()
add("### 5.2 Top-10 预算浪费率")
add()
rows = []
for _, r in WASTE.iterrows():
    rows.append([r["score"], int(r["top10_nonexpr"]), f"{100*float(r['waste_rate']):.1f}%",
                 int(r["gated_top10_nonexpr"]), f"{100*float(r['gated_top10_expr_rate']):.1f}%"])
table(["score", "无门控 Top10 未表达", "浪费率", "门控后 Top10 未表达", "门控后有效表达率"], rows)
add("四个结构打分（iPTM/ipSAE_min/ipLock/STILL-REM）在无表达门控时都将 7/10 的合成预算浪费在未表达候选；串联表达门控后 Top10 有效表达率均为 80%（仍各有 2 条未表达）。")
add()
add("### 5.3 14 条已表达 VHH 全景")
add()
rows = []
for _, r in E14.iterrows():
    rows.append([r["job_id"], r["kd_group"], int(r["rank_all96_ipTM"]), int(r["rank_all96_ipLock"]),
                 f3(r["ipTM"]), f3(r["iptm_asym"]), f3(r["ipLock"]), f3(r["S_STILL_REM"]),
                 f3(r["STILL_v2_all96"]), f3(r["S_hot"]), f3(r["S_harm"]), f3(r["S_spec"]),
                 f3(r["S_pre"]), f3(r["z_REM"]), f3(r["z_elec"]), f3(r["z_dewet"]),
                 int(r["n_unsat_buried_polar"]), f2(r["min_glyco_dist"])])
table(["job_id", "KD组", "全96 ipTM rank", "全96 ipLock rank", "ipTM", "iptm_asym", "ipLock", "STILL-REM", "STILL_v2", "S_hot", "S_harm", "S_spec", "S_pre", "z_REM", "z_elec", "z_dewet", "未满足极性", "最近糖基化Å"], rows)
add("**两条弱阳性**：")
add("- `b2_29`（120.56 μM，排名 30，ipTM 0.728）：ipLock=-0.891、STILL-REM=-0.734、STILL_v2=-0.350，S_hot=0.181、S_harm=0.258、S_spec=0.922、S_pre=0.777，z_REM=-0.098、z_elec=0.033、z_dewet=-1.092，未满足埋藏极性 13。主要短板是 S_hot/S_harm（定位/协同）与 z_REM/z_dewet（化学/去溶剂化），不是 S_spec/S_pre。")
add("- `b2_15`（548.81 μM，排名 87，ipTM 0.271）：ipLock=-1.920、STILL-REM=-1.479、S_hot=0.027、S_harm=0、S_spec=0.773、S_pre=0.700；z_REM=1.525、z_elec=0.781 较好，z_dewet=-0.212 未低于 TP P25（-0.834）。它的主要短板是定位/协同（S_harm 归零），而非介观化学；但 b2_15 同时是极弱 SPR 阳性（548.81 μM），且本结果仅 seed 0、单 diffusion sample，排名 87 可能叠加采样波动与弱亲和力效应，不能据此断言其结构上完全不能结合。")
add("- 与 9 条 KD=0 已表达样本相比，两条弱阳性的 ipTM/ipLock/STILL-REM 均位于中后段（b2_29 第 30/29/28，b2_15 第 87/86/77），未出现可解释纳摩尔级亲和力的结构锁定特征。")
add()
add("### 5.4 3 条已表达但 KD 空白候选")
add()
rows = []
for _, r in KDB.iterrows():
    rows.append([r["job_id"], f3(r["ipTM"]), f3(r["iptm_asym"]), f3(r["ipLock"]), f3(r["S_STILL_REM"]),
                 f3(r["STILL_v2_all96"]), f3(r["S_hot"]), f3(r["S_harm"]), f3(r["S_spec"]),
                 f3(r["S_pre"]), f3(r["z_REM"]), f3(r["z_elec"]), f3(r["z_dewet"]),
                 int(r["n_unsat_buried_polar"]), int(r["n_unsat_buried_charged"]),
                 f2(r["min_glyco_dist"]), f2(r["frac_contacts_in_IL6_site"]),
                 int(r["epitope_cluster"]), int(r["rank_all96_ipTM"])])
table(["job_id", "ipTM", "iptm_asym", "ipLock", "STILL-REM", "STILL_v2", "S_hot", "S_harm", "S_spec", "S_pre", "z_REM", "z_elec", "z_dewet", "未满足极性", "未满足带电", "最近糖基化Å", "IL6重叠", "簇", "全96 rank"], rows)
add("`b2_47` 是三条中唯一高置信候选（iPTM 0.883、全 96 第 5、ipLock -0.251、STILL-REM -0.220、STILL_v2 1.292），但它仍有 z_dewet=-0.836（略低于 TP P25）、未满足极性 17、且 IL6 表位重叠 75%，值得优先补测；`b2_36`（ipTM 0.664、最近糖基化 6.09 Å）与 `b2_14`（ipTM 0.399）明显更弱。三者的完整 7 轴/表位/糖基化/ stalk 病理卡见 `batch2_kd_blank_cards.csv`。")
add()
add("## 6. Module 5：96 条综合病因分类谱")
add()
add("### 6.1 规则与阈值（未拟合任何权重）")
add("- **E1 表达/骨架风险**：net_q<+2.0 或 pI<8.65 或缺失 WGQGT 或（Batch1 强酸低芳香：net_q<0 且 arom_pct<5%）。")
add("- **E2 定位未锁死**：ipLock<UNSEEN_TP P25，或 S_hot/S_harm/S_spec/S_pre 任一 <UNSEEN_TP P10。")
add("- **E3 介观化学/去润湿**：z_REM/z_elec/z_dewet 任一 <0 或 <UNSEEN_TP P25；或 n_bb>0；或 n_clashes>0。")
add("- **E4 结构语境/表位陷阱**：接触 >331 残基占比 ≥20%（stalk）或最近糖基化位点 <8 Å。")
add("- **E5 残余未解释**：E1–E4 均未命中且 KD=0。")
add()
rows = []
for _, r in S8.iterrows():
    rows.append([r["group"], int(r["n"]), f"{int(r['E1_Expression_Scaffold_Risk_count'])} ({100*float(r['E1_Expression_Scaffold_Risk_frac']):.1f}%)",
                 f"{int(r['E2_Localization_Deficit_count'])} ({100*float(r['E2_Localization_Deficit_frac']):.1f}%)",
                 f"{int(r['E3_Mesoscopic_Chemistry_Dewetting_count'])} ({100*float(r['E3_Mesoscopic_Chemistry_Dewetting_frac']):.1f}%)",
                 f"{int(r['E4_Structural_Context_Epitope_count'])} ({100*float(r['E4_Structural_Context_Epitope_frac']):.1f}%)",
                 f"{int(r['E5_Unexplained_Residual_HighScore_ZeroHit_count'])} ({100*float(r['E5_Unexplained_Residual_HighScore_ZeroHit_frac']):.1f}%)",
                 f"{int(r['any_alarm_count'])} ({100*float(r['any_alarm_frac']):.1f}%)", int(r["n_multi_cause_ge2"])])
table(["group", "n", "E1", "E2", "E3", "E4", "E5", "任一告警", "≥2 类"], rows)
add("**重叠与饱和的诚实说明**：全部 96 条均至少命中 E1–E4 之一；E1 对 89/96、E2 92/96、E3 96/96 命中。E3 命中 100% 是因为规则允许 z<0，而外部 TP 的 z_dewet 中位本身为 -0.460（z<0 不构成绝对短板）。若改用严格 `任一 3D 轴 < UNSEEN_TP P25`，Batch1 VHH仍为 24/30（80.0%）、MiniProtein 16/18（88.9%）、Batch2 全池 42/48（87.5%）。因此本分类谱更适合作为“可解释的检查清单/漏斗”，不应当作已经校准的病因分类器；E5=0 也不证明每条的物理原因已被唯一确定。")
add("各规则子项命中：E1 net_q<2 82/96、pI<8.65 59/96、缺 WGQGT 50/96、Batch1 酸低芳香 16/96；E2 ipLock<P25 92/96、S_hot<P10 78/96、S_harm<P10 70/96、S_spec<P10 46/96、S_pre<P10 38/96；E3 任一化学轴<0 96/96、<TP P25 82/96、n_bb>0 0/96、clash 33/96；E4 stalk 1/96、glyco<8 33/96。E5 残余未解释 **0 条**（`unexplained_zero_hit_list.csv` 为空）。")
add()
add("### 6.2 Figure 7 数据")
add()
rows = []
for _, r in FIG7.iterrows():
    rows.append([r["axis"], f2(r["unseen_tp_p25"]), f2(r["unseen_tp_p50"]), f2(r["unseen_tp_p75"]),
                 f3(r["Batch1_VHH_median"]), f3(r["Batch1_MiniProtein_median"]),
                 f3(r["Batch2_VHH_all_median"]), f3(r["Batch2_VHH_expr_median"])])
table(["axis", "UNSEEN TP P25", "P50", "P75", "Batch1 VHH 中位", "Batch1 Mini 中位", "Batch2 全池 中位", "Batch2 已表达 中位"], rows)
add("完整重点案例（b1_Prot14/7/17/1、b2_29、b2_15、b2_47）坐标见 `fig_data_7axis_reference_band.csv`。")
add()
add("## 7. Module 6：GPU 复核（已完成）")
add()
add("聚焦子集 = iPTM≥0.75（24 条）∪ Batch2 已表达（14 条），去重后 **35 条**；输入脚本见 `optional_gpu/`，原始输出见同归档 `IL6R_gpu_optional_2026-12-19/`，摘要见 `GPU_OPTIONAL_RUN_SUMMARY.md`。")
add("- **2026-12-19 实际执行**：RTX 6000D 85GB；Boltz-2 seeds 1–4 各 35/35 全部完成（合计 34m39s）；Chai-1 35/35 完成（CIF + PAE + pLDDT + scores，单序列、ESM、1 sample；最终成功运行约 36 分钟）。实例在收完数据后已执行 `shutdown -h now`。")
add("- **Chai-1 运行环境**：Chai-1 v0.6.1 在默认 `torch 2.6.0+cu124` 下因 RTX 6000D (sm_120) 无可用内核而失败（`no kernel image is available`）；改用 base `torch 2.8.0+cu128` 后成功，失败日志保留在 `IL6R_gpu_optional_2026-12-19/optional_gpu/chai1_run_torch26_failure.log`。")
add("- **种子稳定性**：四个高 iPTM 零命中 MiniProtein（b1_Prot14/1/7/17）在 seeds 0–4 中均保持 **ipLock/STILL-REM 前四**，iPTM 均值 0.887–0.939；高 iPTM 不是单种子采样伪影。b2_15 iPTM 均值 0.303（0.153–0.566；排名 28–35/35），低分稳定。b2_47 iPTM 均值 0.832（0.658–0.896；排名 4–23/35），种子间排名不稳；b1_Ab24 也类似（2–27/35）。")
add("- **排名重现性**：seed 0 与 seeds 1–4 的 Spearman 为 iPTM 0.62–0.70、ipLock 0.61–0.70、STILL-REM 0.56–0.73；单个候选排名只有中等重现性，Top-set 成员比精确名次更可靠。")
add("- **跨引擎**：Chai-1（单序列、无 MSA）与 Boltz-2 iPTM 的 Spearman 仅 0.35（vs seed 0）/0.26（vs seed mean）。Chai top 为 b1_Ab24；四个 Boltz-high MiniProtein 中 b1_Prot7 在 Chai 仅 rank 13。跨引擎一致性有限；由于 Chai 未用 MSA，不能单凭此否定 Boltz 结论，但高 iPTM 排序应视为模型相关。")
add()
add("## 8. 下一轮 IL-6R 设计的可落地排障建议")
add("1. **取消/禁用零命中池内的 STILL v2 池内标准化**：失败的 Batch1 中 25–50% 的候选会因此被抬到正值；改用本报告的 UNSEEN_TP 绝对分位带或 ipLock/STILL-REM 单复合物分数作为主排序，池内 Z 只可作为诊断特征。")
add("2. **把表达门控前置且用 pI 优先**：Batch2 中 pI<8.65 的 20 条全部未表达（0% 表达），比 net_q<2.0（5/37 漏网）更硬；建议 `pI≥8.65` 作为富集门，net_q≥+2.0 作为第二层并允许 5 条边界候选进入少数测试。Top10 合成预算的未表达浪费可从 70% 降到 20%。")
add("3. **MiniProtein 先做可生产性/电荷与芳香约束**：Top4 高 iPTM 零命中 MiniProtein 全部是强酸低芳香（pI 4.1–5.5，net_q -2.4 至 -10.4）；它们的最高 ipLock 并不意味着可成药。下一轮将 pI/net_q/芳香比例作为硬过滤，并对 z_REM/z_dewet 与未满足极性做界面级约束。")
add("4. **VHH 的真正主战场是 S_hot/S_harm 而非 S_spec**：四子群都亏在 S_hot/S_harm/ipLock，S_spec 在 Batch1 VHH 中位 0.86 已接近外部 TP（0.94）但仍显著低；同时 42/96 的 ipSAE_min 与 S_harm 为 0。下一轮应针对 PAE 定向锁定（双向 S_bt/S_tb）而非单纯提高 pLDDT。")
add("5. **增加糖基化遮挡约束**：33/96 距 N-糖基化 Asn <8 Å，高 iPTM 组 6/15；尤其是 b1_Ab30、b1_Ab15、b1_Prot12、b1_Ab16、b1_Ab24、b1_Ab27。设计/筛选阶段加入 Asn ND2/CG 的排斥项或 surface mimic。")
add("6. **stalk 与表位检查要保留但不要过度叙事**：本战役仅 1/96 命中 stalk 规则；高 iPTM 假阳性更多在 IL6 面（簇 8）或非 IL6 面（簇 11），不是单一“非功能表位”。下一轮按簇做对照实验，区分表位与界面质量。")
add("7. **多 seed/多引擎结果用于优先级**：35 条聚焦子集已完成 seeds 1–4 与 Chai-1。四个高 iPTM MiniProtein 的高分跨 seed 稳定，说明下一轮应优先修表达/化学/界面问题，而不是继续加 seed；b2_15 低分稳定，其弱 SPR 阳性不能用高结构置信度解释；b2_47 seed 0 高但跨 seed 排名 4–23/35，b1_Ab24 在 Chai top 但 Boltz seed 排名 2–27/35，二者在获得实验复现前不宜作为强优先候选。")
add("8. **论文表述**：只能把外部 TP 分位、效应量与池内定标失真作为主要结论；不要对仅 2 条弱阳性计算或宣称结合 AUROC/AUPRC 的统计显著性。")
add()
add("## 9. 重要局限")
add("- 96 条均为 Boltz-2 单 seed、单 diffusion sample（seed 0）；仅 35 条聚焦子集补跑了 seeds 1–4 与 Chai-1（Chai 为单序列、无 MSA）。因此种子噪声只在子集被部分量化；主基准对比也使用冻结 Boltz-2 外部切片，但不同池的采样噪声可能影响排序。")
add("- 仅 2 条 SPR 阳性且均为百微摩尔级弱结合；无法用该数据集可靠校准结合分类器，也不能把 iPTM/ipLock/STILL-REM 当作亲和力。")
add("- Batch1 缺少表达标注；KD=0 可能表示未测出、未测或未表达，不能与 Batch2 的 14/34 表达标注等价。")
add("- 靶点构型为 20–355；1N26/8D82 等实验构建体为 20–344/20–331，C 端柔性 stalk 的包含可能影响局部构象与 glyco 距离。")
add("- glyco 距离是静态重原子距离，不是糖链构象或糖基化位点占据的真实空间冲突；stalk 接触也是静态预测，未考虑膜环境。")
add("- 外部参照是 5 个 Boltz-2 外部 cohort 的混合 TP/TN，并非 IL6R 匹配集；它只提供“同为 Boltz-2 的绝对物理坐标”，不能替代 IL6R 特异性校准。")
add("- E1–E4 是任务规定的宽规则（尤其 E3 的 z<0），本报告已显示其在外部 TP 上也过宽；严格 P25 版本仍 80–89% 命中，说明这些规则需要下一代收紧或改成分位点连续评分。")
add("- 本报告未做分子动力学、糖链建模、实验复核或膜蛋白全长相容性；所有结论均为结构预测的事后统计。")
add()
add("## 10. 文件清单")
for f in ["il6r_96_master_table.csv", "external_boltz2_reference_quantiles.csv", "pool_distortion_v2_vs_rem.csv",
          "il6r_epitope_glycan_stalk_audit.csv", "high_iptm_false_positive_cards.csv",
          "batch2_expressed14_diagnostic.csv", "etiology_taxonomy_96.csv", "etiology_summary_by_batch.csv",
          "fig_data_7axis_reference_band.csv", "external_5820_still_rem_scope_p0.csv",
          "subgroup_vs_external_reference_tests.csv", "ddg_rank_audit_batch1.csv",
          "high_iptm_and_miniprotein_vs_external_tests.csv", "batch2_expression_orthogonality.csv",
          "batch2_top10_budget_waste.csv", "batch2_expression_gate_summary.csv",
          "batch2_expressed_group_summary.csv", "batch2_kd_blank_cards.csv",
          "epitope_jaccard_matrix.csv", "epitope_cluster_summary.csv", "il6r_glyco_sites.csv",
          "reference_8d82_interface_sites.csv", "unexplained_zero_hit_list.csv",
          "00_LOCATION_AND_NUMBERING_CHECK.md", "feature_reproduction_validation.txt",
          "exact_head_reproduction_validation.txt"]:
    add(f"- `results/{f}`")
add("- `optional_gpu/`：`focus_subset.csv`、`focus_inputs_yaml/`、`focus_fasta/`、`run_boltz2_seeds1to4.sh`、`run_chai1_spotlight.sh`、`run_chai1_spotlight.py`、`README.md`")
add("- 同归档 `IL6R_gpu_optional_2026-12-19/`：35 条聚焦子集的 Boltz-2 seeds 1–4、Chai-1、目标 MSA、日志与分析（详见 `GPU_OPTIONAL_RUN_SUMMARY.md`）。")
add("- `MANIFEST_SHA256.txt`：全部核心脚本/结果文件的 SHA-256 清单。")
add()
add("### 可直接写入 Results 的骨架表述（带条件）")
add("在 96 条已完成的 IL6R de novo binder 战役中（78 条 VHH + 18 条 MiniProtein；仅 2 条弱 SPR 阳性），Boltz-2 共折叠模型在四个子群上均系统性低于外部 UNSEEN_TARGET 真阳性参考（ipLock/STILL-REM 的 Cliff's delta 约 -0.67 至 -0.86），且失败并非可由单一“错误表位”解释：高 iPTM 零命中假阳性在表达/骨架风险（强酸低芳香）、介观化学（z_REM/z_dewet）、N-糖基化邻近与表位簇之间异质分布。池内 median/MAD 标准化会在全灭的 Batch1 中把 25–50% 的失败设计抬到 STILL v2>0，而单复合物 ipLock/STILL-REM 仍 100% 低于外部 TP P50；这说明小池/低命中池的池内定标不能作为独立证据。表达成功与结构打分正交（结构打分 AUROC 0.43–0.57），pI<8.65 的 20 条在 Batch2 中全部未表达，可作为高优先级预过滤。上述结论基于 96 条单 seed、单 sample 的 Boltz-2 预测与外部非 IL6R 参照；35 条聚焦子集的 seeds 1–4 复核表明四个高 iPTM miniprotein 的高分跨 seed 稳定、b2_15 低分稳定，但单个候选排名仍有中等种子噪声，仍需实验复核。")

report = "\n".join(lines) + "\n"
out = EXP / "IL6R_POSTMORTEM_DIAGNOSIS_REPORT.md"
out.write_text(report, encoding="utf-8")
print("wrote", out, len(report), "chars")
