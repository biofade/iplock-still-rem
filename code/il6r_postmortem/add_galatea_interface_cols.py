# -*- coding: utf-8 -*-
"""Add the Galatea interface-tool counts (used in the user's examples) alongside
the frozen-benchmark baseline counts, without overwriting either."""
from pathlib import Path
import pandas as pd

EXP = Path(r"D:\dsh\downloads\paper3_supplement_experiments\exp5_il6r_postmortem")
RES = EXP / "results"
M = pd.read_csv(RES / "il6r_96_master_table.csv", encoding="utf-8-sig")
P = pd.read_csv(r"D:\dsh\downloads\IL6R_cofold_2026-12-19\analysis\summary_full.csv", encoding="utf-8-sig")
cols = {
    "interface_hbonds": "interface_hbonds_galatea",
    "interface_salt_bridges": "interface_salt_bridges_galatea",
    "interface_contact_pairs": "interface_contact_pairs_galatea",
    "interface_plddt": "interface_plddt_galatea",
    "buried_area_A2": "buried_area_A2_galatea",
    "n_clashes": "n_clashes_1p5A_galatea",
}
keep = ["job_id"] + list(cols)
P2 = P[keep].rename(columns=cols)
for c in P2.columns:
    if c != "job_id" and c in M.columns:
        M = M.drop(columns=[c])
M = M.merge(P2, on="job_id", how="left")
M.to_csv(RES / "il6r_96_master_table.csv", index=False)
print("added", list(P2.columns[1:]), "shape", M.shape)
