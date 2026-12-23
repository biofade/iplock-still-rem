# -*- coding: utf-8 -*-
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, r"D:\dsh\work\still_v7")
sys.path.insert(0, r"D:\dsh\downloads\STILL_HEAD_EXACT\code")
import build_exact_head_frozen as beh

EX = Path(r"D:\dsh\downloads\STILL_HEAD_EXACT")
F = pd.read_csv(EX / "features" / "exact_head_per_complex_full_external.csv", low_memory=False)
priors = json.loads((EX / "exact_head_priors.json").read_text())
group = F[(F["cohort"] == "ABG") & (F["target"] == "PD-L1")].copy().reset_index(drop=True)
print("validation group ABG|PD-L1 rows", len(group))
E = beh.derive_base(group)
E = beh.compute_p3(E, priors)
E = beh.compute_outer(E, priors)
E = beh.compute_final(E, priors)
E["STILL_v2_calc"] = (0.75 * E["Z0"] + 0.25 * 0.5 * (E["z_A"] + E["z_B"])
                      - 0.5 * np.tanh(E["n_bb"] / 2.0))
B = pd.read_pickle(r"D:\dsh\work\paper_bundle\base_scores.pkl")
M = E.merge(B[["uid", "S_bt", "S_tb", "S_harm", "S_hot", "S_spec", "Psi0",
               "Z0", "z_A", "z_B", "STILL_v2", "n_bb"]], on="uid", suffixes=("", "_ref"))
for c in ["S_bt", "S_tb", "S_harm", "S_hot", "S_spec", "Psi0", "Z0", "z_A", "z_B", "n_bb", "STILL_v2_calc"]:
    ref = "STILL_v2" if c == "STILL_v2_calc" else c
    a = pd.to_numeric(M[c], errors="coerce")
    b = pd.to_numeric(M["STILL_v2" if c == "STILL_v2_calc" else c + "_ref"], errors="coerce")
    print(c, "max_abs_diff", float((a - b).abs().max()), "n", int((a - b).notna().sum()))
