# -*- coding: utf-8 -*-
import pandas as pd
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 80)
RES = r"D:\dsh\downloads\paper3_supplement_experiments\exp5_il6r_postmortem\results"
M = pd.read_csv(RES + r"\il6r_96_master_table.csv", encoding="utf-8-sig")
T = pd.read_csv(RES + r"\subgroup_vs_external_reference_tests.csv")
TP = T[(T.reference == "UNSEEN_TP")]
print("=== subgroup significant deficits vs UNSEEN_TP (p_bh<0.05) ===")
for sg in TP.subgroup.unique():
    d = TP[(TP.subgroup == sg) & (TP.p_bh < 0.05)]
    print("\n", sg, "n=", int(d.n_sub.iloc[0]) if len(d) else "")
    print(d[["metric", "sub_median", "ref_median", "cliffs_delta", "p_bh"]].to_string(index=False))

print("\n=== expressed 14 ===")
E = pd.read_csv(RES + r"\batch2_expressed14_diagnostic.csv", encoding="utf-8-sig")
cols = ["job_id", "kd_raw", "kd_group", "rank_all96_ipTM", "rank_all96_ipLock", "rank_all96_S_STILL_REM", "ipTM", "iptm_asym", "ipLock", "S_STILL_REM", "STILL_v2_all96", "S_hot", "S_harm", "S_spec", "S_pre", "z_REM", "z_elec", "z_dewet", "n_unsat_buried_polar", "min_glyco_dist"]
print(E[cols].to_string(index=False))

print("\n=== kd blank cards ===")
B = pd.read_csv(RES + r"\batch2_kd_blank_cards.csv", encoding="utf-8-sig")
print(B[["job_id", "ipTM", "iptm_asym", "ipLock", "S_STILL_REM", "STILL_v2_all96", "S_hot", "S_harm", "S_spec", "S_pre", "z_REM", "z_elec", "z_dewet", "n_unsat_buried_polar", "n_unsat_buried_charged", "min_glyco_dist", "frac_contacts_in_IL6_site", "epitope_cluster", "rank_all96_ipTM"]].to_string(index=False))

print("\n=== high iptm cards summary ===")
H = pd.read_csv(RES + r"\high_iptm_false_positive_cards.csv", encoding="utf-8-sig")
print(H[["job_id", "ipTM", "ipLock", "S_STILL_REM", "STILL_v2_all96", "S_hot", "S_harm", "S_spec", "S_pre", "z_REM", "z_elec", "z_dewet", "n_unsat_buried_polar", "n_unsat_buried_charged", "interface_hbonds_galatea", "interface_salt_bridges_galatea", "min_glyco_dist", "stalk_frac_res_gt331", "frac_contacts_in_IL6_site", "epitope_cluster", "is_batch1_top4_miniprotein"]].to_string(index=False))

print("\n=== etiology summary (transpose) ===")
S = pd.read_csv(RES + r"\etiology_summary_by_batch.csv")
print(S.T.to_string())

print("\n=== strict flags counts ===")
# strict E3 below TP p25 on any axis
for g, mask in [("Batch1_VHH", (M.batch=="batch1")&(M.binder_class=="VHH")),
                ("Batch1_MiniProtein", (M.batch=="batch1")&(M.binder_class=="miniprotein")),
                ("Batch2_all", (M.batch=="batch2")),
                ("Batch2_expr", (M.batch=="batch2")&(M.expressed_bool==True))]:
    D = M[mask]
    strict = (D.z_REM < 0.752029) | (D.z_elec < 0.403901) | (D.z_dewet < -0.834366)
    print(g, "n", len(D), "strict_any_chem_below_TPp25", int(strict.sum()), round(strict.mean(),3))
print("\n=== glyco/stalk counts ===")
print("glyco<6", M.glyco_conflict_lt6.sum(), "glyco<8", M.glyco_occlusion_lt8.sum(), "glyco<10", M.glyco_occlusion_lt10.sum())
print("stalk>=0.2", (M.stalk_frac_res_gt331>=0.2).sum())
print("high iptm glyco<8", int(((M.high_iptm_zero_hit==True)&(M.glyco_occlusion_lt8==True)).sum()), "of", int((M.high_iptm_zero_hit==True).sum()))
print("high iptm stalk>=0.2", int(((M.high_iptm_zero_hit==True)&(M.stalk_frac_res_gt331>=0.2)).sum()))
print("\n=== cluster summary ===")
C = pd.read_csv(RES + r"\epitope_cluster_summary.csv")
print(C[["epitope_cluster","n","median_ipTM","median_ipLock","median_STILL_REM","median_stalk_frac_gt331","median_min_glyco_dist","n_high_iptm_zero_hit"]].to_string(index=False))
