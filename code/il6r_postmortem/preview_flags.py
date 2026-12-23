# -*- coding: utf-8 -*-
import pandas as pd
RES = r"D:\dsh\downloads\paper3_supplement_experiments\exp5_il6r_postmortem\results"
M = pd.read_csv(RES + r"\il6r_96_master_table.csv", encoding="utf-8-sig")
print("KD status", M.kd_status.value_counts(dropna=False).to_dict())
flags = ["E1_expr_netq", "E1_expr_pi", "E1_missing_WGQGT", "E1_batch1_acidic_low_arom",
         "E2_ipLock_lt_TPp25", "E2_S_hot_lt_TPp10", "E2_S_harm_lt_TPp10", "E2_S_spec_lt_TPp10", "E2_S_pre_lt_TPp10",
         "E3_any_chem_neg", "E3_any_chem_lt_TPp25", "E3_n_bb", "E3_n_clashes", "E4_stalk_gt331", "E4_glyco_lt8",
         "E1_Expression_Scaffold_Risk", "E2_Localization_Deficit", "E3_Mesoscopic_Chemistry_Dewetting",
         "E4_Structural_Context_Epitope", "E5_Unexplained_Residual_HighScore_ZeroHit"]
for g, mask in [("All96", pd.Series(True, index=M.index)),
                ("Batch1_VHH", (M.batch=="batch1")&(M.binder_class=="VHH")),
                ("Batch1_MiniProtein", (M.batch=="batch1")&(M.binder_class=="miniprotein")),
                ("Batch2_VHH_all", (M.batch=="batch2")),
                ("Batch2_VHH_expr", (M.batch=="batch2")&(M.expressed_bool==True)),
                ("High_iPTM_ZeroHit", M.high_iptm_zero_hit==True)]:
    D = M[mask]
    print("\n", g, "n", len(D))
    print({f: (int(D[f].sum()), round(float(D[f].mean()), 3)) for f in flags if f in D.columns})
print("\nhigh iptm group etiology labels")
print(M[M.high_iptm_zero_hit==True][["job_id","etiology_labels","n_alarm_causes","E1_Expression_Scaffold_Risk","E2_Localization_Deficit","E3_Mesoscopic_Chemistry_Dewetting","E4_Structural_Context_Epitope"]].to_string(index=False))
print("\ncluster 8 median IL6 overlap", M[M.epitope_cluster==8]["frac_contacts_in_IL6_site"].median())
print("cluster 12 median IL6 overlap", M[M.epitope_cluster==12]["frac_contacts_in_IL6_site"].median())
print("cluster 11 median IL6 overlap", M[M.epitope_cluster==11]["frac_contacts_in_IL6_site"].median())
print("KD counts by batch")
print(M.groupby(["batch","binder_class","kd_status"]).size().to_string())
