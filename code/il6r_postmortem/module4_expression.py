# -*- coding: utf-8 -*-
"""Module 4: Batch 2 expression orthogonality and expressed-14 diagnostics.

Fixed (2026-12-21):
  - Portable relative paths inside 02_原始数据/.
  - Reports BOTH the single-threshold pI >= 8.65 gate (28/48 pass, 14/28 expr,
    Top-10 waste 50%-60%) AND the joint physicochemical gate (net_q_pH7.4 >= 2.0
    AND pI >= 8.65; 11/48 pass, 9/11 expr, Top-10 waste 70% -> 20%).
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import mannwhitneyu, fisher_exact

EXP = Path(__file__).resolve().parents[1]
RES = EXP / "results"
M = pd.read_csv(RES / "il6r_96_master_table.csv", encoding="utf-8-sig")
B2 = M[M["batch"] == "batch2"].copy()
B2["expr"] = B2["expressed_bool"].astype(bool)
assert B2["expr"].sum() == 14 and len(B2) == 48


def auroc(pos, neg):
    pos = pd.to_numeric(pd.Series(pos), errors="coerce").dropna().to_numpy(float)
    neg = pd.to_numeric(pd.Series(neg), errors="coerce").dropna().to_numpy(float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float((np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg)))


CONT = ["net_q_pH7.4", "pI", "arom_pct", "GRAVY",
        "ipTM", "ipSAE_min", "ipSAE_max", "ipLock", "S_STILL_REM", "S_pre", "z_chem_mean",
        "complex_plddt", "interface_pLDDT", "dSASA"]
BIN = {"is_QLVES": ("scaffold_type", "QLVES"), "has_W103_WGQGT": ("has_W103_WGQGT", True)}

rows = []
for f in CONT:
    pos = B2.loc[B2["expr"], f]
    neg = B2.loc[~B2["expr"], f]
    p = mannwhitneyu(pd.to_numeric(pos, errors="coerce").dropna(),
                     pd.to_numeric(neg, errors="coerce").dropna(),
                     alternative="two-sided", method="auto").pvalue
    rows.append(dict(feature=f, feature_type="continuous",
                     n_expr=int(pos.notna().sum()), n_nonexpr=int(neg.notna().sum()),
                     mean_expr=float(pd.to_numeric(pos, errors="coerce").mean()),
                     mean_nonexpr=float(pd.to_numeric(neg, errors="coerce").mean()),
                     median_expr=float(pd.to_numeric(pos, errors="coerce").median()),
                     median_nonexpr=float(pd.to_numeric(neg, errors="coerce").median()),
                     AUROC=auroc(pos, neg), mannwhitney_p=float(p),
                     fisher_p=np.nan, odds_ratio=np.nan))
for name, (col, target) in BIN.items():
    feat = (B2[col] == target) if col == "scaffold_type" else (B2[col].astype(bool) == target)
    e = B2["expr"].to_numpy(bool)
    x = feat.to_numpy(bool)
    a = int(np.sum(e & x)); b = int(np.sum(e & ~x)); c = int(np.sum(~e & x)); d = int(np.sum(~e & ~x))
    orr, p = fisher_exact([[a, b], [c, d]], alternative="two-sided")
    rows.append(dict(feature=name, feature_type="binary",
                     n_expr=int(e.sum()), n_nonexpr=int((~e).sum()),
                     mean_expr=float(x[e].mean()), mean_nonexpr=float(x[~e].mean()),
                     median_expr=np.nan, median_nonexpr=np.nan,
                     AUROC=auroc(x[e].astype(float), x[~e].astype(float)),
                     mannwhitney_p=np.nan, fisher_p=float(p), odds_ratio=float(orr),
                     a=a, b=b, c=c, d=d))
T = pd.DataFrame(rows)
T.to_csv(RES / "batch2_expression_orthogonality.csv", index=False)

# Both expression gates explicitly summarized
B2["gate_pi_only"] = pd.to_numeric(B2["pI"], errors="coerce") >= 8.65
B2["gate_joint"] = (pd.to_numeric(B2["net_q_pH7.4"], errors="coerce") >= 2.0) & B2["gate_pi_only"]

gate_rows = []
for gname, gcol in [("joint_netq_ge2_and_pI_ge8.65", "gate_joint"), ("pI_ge8.65_only", "gate_pi_only")]:
    a = int(((B2[gcol]) & (B2["expr"])).sum())
    b = int(((B2[gcol]) & (~B2["expr"])).sum())
    c = int(((~B2[gcol]) & (B2["expr"])).sum())
    d = int(((~B2[gcol]) & (~B2["expr"])).sum())
    orr, fp = fisher_exact([[a, b], [c, d]], alternative="two-sided")
    gate_rows.append(dict(gate_name=gname, n=len(B2), gate_pass=int(B2[gcol].sum()),
                          gate_pass_expr=a, gate_pass_nonexpr=b,
                          gate_fail_expr=c, gate_fail_nonexpr=d,
                          gate_pass_expr_rate=(a / (a + b)) if a + b else np.nan,
                          gate_fail_expr_rate=(c / (c + d)) if c + d else np.nan,
                          fisher_p=float(fp), odds_ratio=float(orr)))
pd.DataFrame(gate_rows).to_csv(RES / "batch2_expression_gate_summary.csv", index=False)

# Top-10 budget waste before / after pI-only gate / after joint gate
scores = ["ipTM", "ipSAE_min", "ipLock", "S_STILL_REM"]
wrows = []
for sc in scores:
    s = B2.sort_values([sc, "job_id"], ascending=[False, True], kind="stable")
    top10 = s.head(10)
    s_pi = s[s["gate_pi_only"]].head(10)
    s_joint = s[s["gate_joint"]].head(10)
    wrows.append(dict(
        score=sc,
        top10_n=len(top10),
        top10_nonexpr=int((~top10["expr"]).sum()),
        top10_expr=int(top10["expr"].sum()),
        waste_rate=float((~top10["expr"]).mean()),
        top10_expr_rate=float(top10["expr"].mean()),
        pi_only_top10_n=len(s_pi),
        pi_only_top10_nonexpr=int((~s_pi["expr"]).sum()),
        pi_only_waste_rate=float((~s_pi["expr"]).mean()) if len(s_pi) else np.nan,
        pi_only_top10_expr_rate=float(s_pi["expr"].mean()) if len(s_pi) else np.nan,
        joint_gated_top10_n=len(s_joint),
        joint_gated_top10_nonexpr=int((~s_joint["expr"]).sum()),
        joint_gated_waste_rate=float((~s_joint["expr"]).mean()) if len(s_joint) else np.nan,
        joint_gated_top10_expr_rate=float(s_joint["expr"].mean()) if len(s_joint) else np.nan,
    ))
W = pd.DataFrame(wrows)
W.to_csv(RES / "batch2_top10_budget_waste.csv", index=False)

for col in ["ipTM", "ipLock", "S_STILL_REM", "STILL_v2_all96"]:
    M[f"rank_all96_{col}"] = M[col].rank(ascending=False, method="average")
    B2[f"rank_batch2_{col}"] = B2[col].rank(ascending=False, method="average")
    B2[f"rank_all96_{col}"] = M.set_index("job_id").loc[B2["job_id"], f"rank_all96_{col}"].to_numpy()

exp14 = B2[B2["expr"]].copy()
exp14["kd_group"] = np.where(exp14["kd_status"] == "positive", "weak_positive",
                      np.where(exp14["kd_status"] == "zero", "KD0", "KD_blank"))
diag_cols = ["job_id", "name", "kd_raw", "kd_uM", "kd_status", "kd_group",
             "rank_batch2_ipTM", "rank_batch2_ipLock", "rank_batch2_S_STILL_REM",
             "rank_all96_ipTM", "rank_all96_ipLock", "rank_all96_S_STILL_REM",
             "ipTM", "iptm_asym", "ipSAE_min", "ipSAE_max", "ipLock",
             "STILL_v2_all96", "S_STILL_REM", "S_STILL_REM_uniform",
             "S_hot", "S_harm", "S_spec", "S_pre", "S_bt", "S_tb",
             "z_REM", "z_elec", "z_dewet", "z_chem_mean", "S_loc",
             "n_unsat_buried_polar", "n_unsat_buried_charged", "n_buried_polar",
             "wrap_hbond_term", "interface_hbonds", "interface_hbonds_galatea",
             "n_interface_salt_bridges_res_pairs", "interface_salt_bridges_galatea",
             "complex_plddt", "interface_pLDDT", "interface_plddt_galatea", "dSASA",
             "pI", "net_q_pH7.4", "arom_pct", "GRAVY", "scaffold_type",
             "has_W103_WGQGT", "ddg_rank",
             "n_interface_residues_B", "frac_contacts_in_IL6_site", "frac_contacts_in_gp130_site",
             "stalk_frac_res_gt331", "min_glyco_dist", "glyco_conflict_lt6", "glyco_occlusion_lt8",
             "epitope_cluster", "epitope_nn_job", "epitope_nn_jaccard"]
exp14[[c for c in diag_cols if c in exp14.columns]].to_csv(RES / "batch2_expressed14_diagnostic.csv", index=False)

summ_cols = ["ipTM", "iptm_asym", "ipLock", "S_STILL_REM", "STILL_v2_all96", "S_hot", "S_harm",
             "S_spec", "S_pre", "z_REM", "z_elec", "z_dewet", "n_unsat_buried_polar",
             "n_unsat_buried_charged", "wrap_hbond_term", "complex_plddt", "interface_pLDDT",
             "dSASA", "frac_contacts_in_IL6_site", "min_glyco_dist"]
gs = exp14.groupby("kd_group")[summ_cols].agg(["count", "median", "mean"])
gs.columns = ["_".join(c) for c in gs.columns]
gs = gs.reset_index()
gs.to_csv(RES / "batch2_expressed_group_summary.csv", index=False)

M.to_csv(RES / "il6r_96_master_table.csv", index=False)
print("gate summary:\n", pd.DataFrame(gate_rows).to_string(index=False))
print("\nbudget waste:\n", W.to_string(index=False))
