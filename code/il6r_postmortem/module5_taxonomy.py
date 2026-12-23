# -*- coding: utf-8 -*-
"""Module 5: white-box etiology taxonomy and 7-axis reference band data.

Fixed (2026-12-21):
  - Uses portable relative paths inside 02_原始数据/.
  - Recomputes all E1-E5 flags against the clean UNSEEN_TARGET TP quantiles
    (n=160 after the 2026-12-22 target-alias correction; previously n=179).
"""
from pathlib import Path
import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
RES = EXP / "results"
M = pd.read_csv(RES / "il6r_96_master_table.csv", encoding="utf-8-sig")
Q = pd.read_csv(RES / "external_boltz2_reference_quantiles.csv")
TP = Q[(Q["subset"] == "UNSEEN_TARGET") & (Q["label"] == "TP")].set_index("metric")
ALLTP = Q[(Q["subset"] == "ALL_EXTERNAL") & (Q["label"] == "TP")].set_index("metric")

ip_lock_p25 = float(TP.loc["ipLock", "p25"])
loc_p10 = {m: float(TP.loc[m, "p10"]) for m in ["S_hot", "S_harm", "S_spec", "S_pre"]}
chem_p25 = {m: float(TP.loc[m, "p25"]) for m in ["z_REM", "z_elec", "z_dewet"]}

M = M.copy()
M["E1_expr_netq"] = pd.to_numeric(M["net_q_pH7.4"], errors="coerce") < 2.0
M["E1_expr_pi"] = pd.to_numeric(M["pI"], errors="coerce") < 8.65
M["E1_missing_WGQGT"] = M["has_W103_WGQGT"].astype(bool) == False
M["E1_batch1_acidic_low_arom"] = (M["batch"] == "batch1") & (pd.to_numeric(M["net_q_pH7.4"], errors="coerce") < 0.0) & (pd.to_numeric(M["arom_pct"], errors="coerce") < 5.0)
M["E1_Expression_Scaffold_Risk"] = M[["E1_expr_netq", "E1_expr_pi", "E1_missing_WGQGT", "E1_batch1_acidic_low_arom"]].any(axis=1)

M["E2_ipLock_lt_TPp25"] = pd.to_numeric(M["ipLock"], errors="coerce") < ip_lock_p25
for m, thr in loc_p10.items():
    M[f"E2_{m}_lt_TPp10"] = pd.to_numeric(M[m], errors="coerce") < thr
M["E2_Localization_Deficit"] = M[["E2_ipLock_lt_TPp25"] + [f"E2_{m}_lt_TPp10" for m in loc_p10]].any(axis=1)

M["E3_any_chem_neg"] = (pd.to_numeric(M["z_REM"], errors="coerce") < 0) | (pd.to_numeric(M["z_elec"], errors="coerce") < 0) | (pd.to_numeric(M["z_dewet"], errors="coerce") < 0)
M["E3_any_chem_lt_TPp25"] = (pd.to_numeric(M["z_REM"], errors="coerce") < chem_p25["z_REM"]) | (pd.to_numeric(M["z_elec"], errors="coerce") < chem_p25["z_elec"]) | (pd.to_numeric(M["z_dewet"], errors="coerce") < chem_p25["z_dewet"])
M["E3_n_bb"] = pd.to_numeric(M["n_bb"], errors="coerce") > 0
M["E3_n_clashes"] = (pd.to_numeric(M["n_clashes"], errors="coerce") > 0) | (pd.to_numeric(M["n_clashes_1p5A_galatea"], errors="coerce") > 0)
M["E3_Mesoscopic_Chemistry_Dewetting"] = M[["E3_any_chem_neg", "E3_any_chem_lt_TPp25", "E3_n_bb", "E3_n_clashes"]].any(axis=1)

M["E4_stalk_gt331"] = pd.to_numeric(M["stalk_frac_res_gt331"], errors="coerce") >= 0.20
M["E4_glyco_lt8"] = pd.to_numeric(M["min_glyco_dist"], errors="coerce") < 8.0
M["E4_Structural_Context_Epitope"] = M[["E4_stalk_gt331", "E4_glyco_lt8"]].any(axis=1)

alarm_cols = ["E1_Expression_Scaffold_Risk", "E2_Localization_Deficit", "E3_Mesoscopic_Chemistry_Dewetting", "E4_Structural_Context_Epitope"]
M["n_alarm_causes"] = M[alarm_cols].sum(axis=1)
M["any_alarm"] = M["n_alarm_causes"] > 0
M["E5_Unexplained_Residual_HighScore_ZeroHit"] = (~M["any_alarm"]) & (M["kd_status"] == "zero")
M["E5_high_iptm_subset"] = M["E5_Unexplained_Residual_HighScore_ZeroHit"] & (pd.to_numeric(M["ipTM"], errors="coerce") >= 0.75)

cause_labels = []
for _, r in M.iterrows():
    labs = []
    if r["E1_Expression_Scaffold_Risk"]: labs.append("E1_Expression_Scaffold_Risk")
    if r["E2_Localization_Deficit"]: labs.append("E2_Localization_Deficit")
    if r["E3_Mesoscopic_Chemistry_Dewetting"]: labs.append("E3_Mesoscopic_Chemistry_Dewetting")
    if r["E4_Structural_Context_Epitope"]: labs.append("E4_Structural_Context_Epitope")
    if r["E5_Unexplained_Residual_HighScore_ZeroHit"]: labs.append("E5_Unexplained_Residual")
    cause_labels.append(";".join(labs) if labs else "none")
M["etiology_labels"] = cause_labels

tax_cols = ["job_id", "batch", "name", "binder_class", "kd_raw", "kd_uM", "kd_status",
            "expressed_bool", "group_primary", "ipTM", "ipLock", "S_STILL_REM", "STILL_v2_all96",
            "S_hot", "S_harm", "S_spec", "S_pre", "z_REM", "z_elec", "z_dewet",
            "E1_Expression_Scaffold_Risk", "E2_Localization_Deficit",
            "E3_Mesoscopic_Chemistry_Dewetting", "E4_Structural_Context_Epitope",
            "E5_Unexplained_Residual_HighScore_ZeroHit", "n_alarm_causes", "any_alarm", "etiology_labels",
            "E1_expr_netq", "E1_expr_pi", "E1_missing_WGQGT", "E1_batch1_acidic_low_arom",
            "E2_ipLock_lt_TPp25"] + [f"E2_{m}_lt_TPp10" for m in loc_p10] + [
            "E3_any_chem_neg", "E3_any_chem_lt_TPp25", "E3_n_bb", "E3_n_clashes",
            "E4_stalk_gt331", "E4_glyco_lt8"]
M[tax_cols].to_csv(RES / "etiology_taxonomy_96.csv", index=False)

groups = {
    "Batch1_VHH": (M["batch"] == "batch1") & (M["binder_class"] == "VHH"),
    "Batch1_MiniProtein": (M["batch"] == "batch1") & (M["binder_class"] == "miniprotein"),
    "Batch2_VHH_all": (M["batch"] == "batch2"),
    "Batch2_VHH_expr": (M["batch"] == "batch2") & (M["expressed_bool"] == True),
}
flags = ["E1_Expression_Scaffold_Risk", "E2_Localization_Deficit", "E3_Mesoscopic_Chemistry_Dewetting",
         "E4_Structural_Context_Epitope", "E5_Unexplained_Residual_HighScore_ZeroHit"]
rows = []
for gname, mask in groups.items():
    D = M[mask]
    row = {"group": gname, "n": len(D)}
    for f in flags:
        c = int(D[f].sum())
        row[f + "_count"] = c
        row[f + "_frac"] = c / len(D) if len(D) else np.nan
    row["any_alarm_count"] = int(D["any_alarm"].sum())
    row["any_alarm_frac"] = float(D["any_alarm"].mean())
    row["n_multi_cause_ge2"] = int((D["n_alarm_causes"] >= 2).sum())
    row["n_no_alarm"] = int((~D["any_alarm"]).sum())
    for i in range(len(flags)):
        for j in range(i + 1, len(flags)):
            row[f"overlap_{flags[i][:2]}_{flags[j][:2]}"] = int((D[flags[i]] & D[flags[j]]).sum())
    rows.append(row)
S = pd.DataFrame(rows)
S.to_csv(RES / "etiology_summary_by_batch.csv", index=False)

U = M[M["E5_Unexplained_Residual_HighScore_ZeroHit"] | M["E5_high_iptm_subset"]].copy()
U[["job_id", "batch", "binder_class", "ipTM", "ipLock", "S_STILL_REM", "STILL_v2_all96",
   "kd_status", "E5_Unexplained_Residual_HighScore_ZeroHit", "E5_high_iptm_subset"]].to_csv(
    RES / "unexplained_zero_hit_list.csv", index=False)

axes = ["S_hot", "S_harm", "S_spec", "S_pre", "z_REM", "z_elec", "z_dewet"]
focus = ["b1_Prot14", "b1_Prot7", "b1_Prot17", "b1_Prot1", "b2_29", "b2_15", "b2_47"]
rows = []
for a in axes:
    row = {"axis": a,
           "unseen_tp_p25": float(TP.loc[a, "p25"]), "unseen_tp_p50": float(TP.loc[a, "p50"]),
           "unseen_tp_p75": float(TP.loc[a, "p75"]),
           "all_external_tp_p25": float(ALLTP.loc[a, "p25"]),
           "all_external_tp_p50": float(ALLTP.loc[a, "p50"]),
           "all_external_tp_p75": float(ALLTP.loc[a, "p75"])}
    for gname, mask in groups.items():
        row[f"{gname}_median"] = float(pd.to_numeric(M.loc[mask, a], errors="coerce").median())
    for job in focus:
        v = M.loc[M["job_id"] == job, a]
        row[job] = float(v.iloc[0]) if len(v) else np.nan
    rows.append(row)
F7 = pd.DataFrame(rows)
F7.to_csv(RES / "fig_data_7axis_reference_band.csv", index=False)

# Save updated master table directly with refreshed etiology columns
M.to_csv(RES / "il6r_96_master_table.csv", index=False)
print("etiology summary:\n", S[["group", "n", "E1_Expression_Scaffold_Risk_count", "E2_Localization_Deficit_count", "E3_Mesoscopic_Chemistry_Dewetting_count", "E4_Structural_Context_Epitope_count", "E5_Unexplained_Residual_HighScore_ZeroHit_count"]].to_string(index=False))
print("E2_ipLock_lt_TPp25:", int(M["E2_ipLock_lt_TPp25"].sum()), "/ 96")
print("E3_any_chem_lt_TPp25:", int(M["E3_any_chem_lt_TPp25"].sum()), "/ 96")
