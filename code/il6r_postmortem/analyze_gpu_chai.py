# -*- coding: utf-8 -*-
"""Summarize Chai-1 spotlight outputs (native confidence + pLDDT/PAE shapes) and
compare Chai-1 iPTM with the Boltz-2 seed-0 iPTM on the same 35 candidates."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EXP = Path(r"D:\dsh\downloads\paper3_supplement_experiments\exp5_il6r_postmortem")
GPU = Path(r"D:\dsh\downloads\IL6R_gpu_optional_2026-12-19")
FOCUS = pd.read_csv(EXP / "optional_gpu/focus_subset.csv", encoding="utf-8-sig")
OUT = GPU / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
M = pd.read_csv(EXP / "il6r_96_master_table.csv", encoding="utf-8-sig").set_index("job_id")
rows = []
for job in FOCUS["job_id"]:
    d = GPU / "optional_gpu" / "chai1_spotlight" / job
    npz = d / "scores.model_idx_0.npz"
    done = d / "done.json"
    rec = {"job_id": job}
    try:
        z = np.load(npz)
        for k in ["aggregate_score", "ptm", "iptm", "has_inter_chain_clashes"]:
            if k in z.files:
                rec[k] = float(np.ravel(z[k])[0])
        if "per_chain_ptm" in z.files:
            rec["chain0_ptm"] = float(np.ravel(z["per_chain_ptm"])[0])
            rec["chain1_ptm"] = float(np.ravel(z["per_chain_ptm"])[1])
        if "per_chain_pair_iptm" in z.files:
            a = np.asarray(z["per_chain_pair_iptm"])
            if a.ndim == 3:
                rec["chain0_to_chain1_iptm"] = float(a[0, 0, 1])
                rec["chain1_to_chain0_iptm"] = float(a[0, 1, 0])
        if "chain_chain_clashes" in z.files:
            rec["chain_chain_clashes"] = int(np.asarray(z["chain_chain_clashes"]).sum())
        rec["chai_scores_ok"] = True
    except Exception as e:
        rec["chai_scores_ok"] = False; rec["error"] = f"{type(e).__name__}: {e}"
    if done.exists():
        try:
            j = json.loads(done.read_text())
            rec["pae_shape"] = str(j.get("pae_shape"))
            rec["plddt_shape"] = str(j.get("plddt_shape"))
            rec["pae_npy_saved"] = j.get("pae_npy_saved")
            rec["plddt_npy_saved"] = j.get("plddt_npy_saved")
        except Exception:
            pass
    try:
        pl = np.load(d / "plddt.npy")
        rec["plddt_mean"] = float(np.mean(pl))
        nA = int(FOCUS.loc[FOCUS["job_id"] == job, "length"].iloc[0])
        rec["nA"] = nA; rec["nTokens"] = int(pl.shape[0])
        if pl.shape[0] == nA + 336:
            rec["binder_plddt_mean"] = float(np.mean(pl[:nA]))
            rec["target_plddt_mean"] = float(np.mean(pl[nA:]))
    except Exception:
        pass
    rec["boltz2_seed0_iptm"] = float(M.loc[job, "ipTM"])
    rec["boltz2_seed0_ipLock"] = float(M.loc[job, "ipLock"])
    rows.append(rec)
D = pd.DataFrame(rows)
D.to_csv(OUT / "gpu_chai1_scores_summary.csv", index=False)
# correlations
comp = D.dropna(subset=["iptm", "boltz2_seed0_iptm"])
if len(comp) >= 3:
    rho = spearmanr(comp["iptm"], comp["boltz2_seed0_iptm"]).correlation
    rho_agg = spearmanr(comp["aggregate_score"], comp["boltz2_seed0_iptm"]).correlation if "aggregate_score" in comp else np.nan
else:
    rho = rho_agg = np.nan
pd.DataFrame([dict(n=len(comp), spearman_chai_iptm_vs_boltz2_seed0_iptm=float(rho),
                   spearman_chai_aggregate_vs_boltz2_seed0_iptm=float(rho_agg))]).to_csv(
    OUT / "gpu_chai1_vs_boltz2_spearman.csv", index=False)
print(D.to_string(index=False))
print("spearman chai iptm vs boltz2 seed0", rho, "aggregate", rho_agg)
