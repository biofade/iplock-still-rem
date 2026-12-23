# -*- coding: utf-8 -*-
import pandas as pd
M = pd.read_csv(r"D:\dsh\downloads\paper3_supplement_experiments\exp5_il6r_postmortem\results\il6r_96_master_table.csv", encoding="utf-8-sig")
B = M[M.batch == "batch2"].copy()
B["expr"] = B.expressed_bool.astype(bool)
B["gate"] = (B["net_q_pH7.4"] >= 2.0) & (B.pI >= 8.65)
print("expressed count", B.expr.sum())
print(B[B.expr][["job_id", "net_q_pH7.4", "pI", "gate", "scaffold_type", "has_W103_WGQGT", "arom_pct", "GRAVY", "kd_status", "ipTM"]].to_string(index=False))
print("non-expr gate pass")
print(B[(~B.expr) & B.gate][["job_id", "net_q_pH7.4", "pI", "scaffold_type", "has_W103_WGQGT", "kd_status"]].to_string(index=False))
print("expr gate fail")
print(B[B.expr & (~B.gate)][["job_id", "net_q_pH7.4", "pI", "scaffold_type", "has_W103_WGQGT"]].to_string(index=False))
