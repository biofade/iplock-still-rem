# -*- coding: utf-8 -*-
"""Refresh diagnostic cards (high-iPTM 16 cards & batch2 expressed 14) with updated clean n=179 percentiles and etiology flags."""
from pathlib import Path
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
RES = EXP / "results"
M = pd.read_csv(RES / "il6r_96_master_table.csv", encoding="utf-8-sig")
T = pd.read_csv(RES / "etiology_taxonomy_96.csv", encoding="utf-8-sig")

# Build clean 16-row high-iPTM false-positive cards from M (preserving existing columns + clean unseen TP percentiles)
old_cards = pd.read_csv(RES / "high_iptm_false_positive_cards.csv", encoding="utf-8-sig")
pct_cols = [f"pct_vs_unseen_target_TP_{a}" for a in ["ipLock", "S_STILL_REM", "S_hot", "S_harm", "S_spec", "S_pre", "z_REM", "z_elec", "z_dewet"]]
keep_cols = [c for c in old_cards.columns if c in M.columns]
for c in pct_cols:
    if c not in keep_cols and c in M.columns:
        keep_cols.append(c)

high_df = M[M["high_iptm_zero_hit"] == True].copy()
high_df = high_df.sort_values(["ipTM", "job_id"], ascending=[False, True], kind="stable")
assert len(high_df) == 16, f"Expected 16 high-iPTM zero-hit cards, got {len(high_df)}"
high_df[keep_cols].to_csv(RES / "high_iptm_false_positive_cards.csv", index=False)
high_df[keep_cols].to_csv(RES / "high_iptm_false_positive_cards_16.csv", index=False)

# Refresh batch2_expressed14_diagnostic.csv with updated taxonomy + percentiles
p_exp14 = RES / "batch2_expressed14_diagnostic.csv"
D = pd.read_csv(p_exp14, encoding="utf-8-sig")
update_cols = [c for c in ["E1_Expression_Scaffold_Risk", "E2_Localization_Deficit",
                           "E3_Mesoscopic_Chemistry_Dewetting", "E4_Structural_Context_Epitope",
                           "E5_Unexplained_Residual_HighScore_ZeroHit", "n_alarm_causes", "any_alarm",
                           "etiology_labels", "E1_expr_netq", "E1_expr_pi", "E1_missing_WGQGT",
                           "E1_batch1_acidic_low_arom", "E2_ipLock_lt_TPp25",
                           "E3_any_chem_neg", "E3_any_chem_lt_TPp25", "E3_n_bb", "E3_n_clashes",
                           "E4_stalk_gt331", "E4_glyco_lt8", "group_primary"] + pct_cols if c in M.columns]
D = D.drop(columns=[c for c in update_cols if c in D.columns])
D = D.merge(M[["job_id"] + update_cols], on="job_id", how="left")
D.to_csv(p_exp14, index=False)

print("Refreshed high_iptm_false_positive_cards.csv:", high_df[keep_cols].shape)
print("Refreshed batch2_expressed14_diagnostic.csv:", D.shape)
