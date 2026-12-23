# -*- coding: utf-8 -*-
"""Module 2: pool-standardization distortion of frozen STILL v2.0 vs ipLock/STILL-REM."""
import numpy as np, pandas as pd
from pathlib import Path

EXP = Path(r"D:\dsh\downloads\paper3_supplement_experiments\exp5_il6r_postmortem")
RES = EXP / "results"
M = pd.read_csv(RES / "il6r_96_master_table.csv", encoding="utf-8-sig")
Q = pd.read_csv(RES / "external_boltz2_reference_quantiles.csv")
tp = Q[(Q["subset"] == "UNSEEN_TARGET") & (Q["label"] == "TP")].set_index("metric")

pools = {
    "Batch1_All48": ("b1_all48", (M["batch"] == "batch1")),
    "Batch1_VHH30": ("b1_vhh30", (M["batch"] == "batch1") & (M["binder_class"] == "VHH")),
    "Batch1_MiniProtein18": ("b1_mini18", (M["batch"] == "batch1") & (M["binder_class"] == "miniprotein")),
    "Batch2_VHH48": ("b2_vhh48", (M["batch"] == "batch2")),
}
rows = []
for label, (suffix, mask) in pools.items():
    D = M[mask]
    n = len(D)
    out = {"pool": label, "n": n}
    for col in ["STILL_v2", "Z0", "z_A", "z_B"]:
        c = f"{col}_{suffix}"
        v = pd.to_numeric(D[c], errors="coerce").dropna().to_numpy(float)
        out[f"{col}_median"] = float(np.median(v)) if len(v) else np.nan
        out[f"{col}_mean"] = float(np.mean(v)) if len(v) else np.nan
        out[f"n_{col}_gt0"] = int(np.sum(v > 0))
        out[f"frac_{col}_gt0"] = float(np.mean(v > 0)) if len(v) else np.nan
    for metric in ["ipLock", "S_STILL_REM"]:
        v = pd.to_numeric(D[metric], errors="coerce").dropna().to_numpy(float)
        out[f"{metric}_median"] = float(np.median(v)) if len(v) else np.nan
        for pc in ["p50", "p25"]:
            thr = float(tp.loc[metric, pc])
            out[f"n_{metric}_lt_TP_{pc}"] = int(np.sum(v < thr))
            out[f"frac_{metric}_lt_TP_{pc}"] = float(np.mean(v < thr)) if len(v) else np.nan
    # 3D chemistry axes
    for axis in ["z_REM", "z_elec", "z_dewet"]:
        v = pd.to_numeric(D[axis], errors="coerce").dropna().to_numpy(float)
        thr25 = float(tp.loc[axis, "p25"])
        out[f"{axis}_median"] = float(np.median(v)) if len(v) else np.nan
        out[f"n_{axis}_lt0"] = int(np.sum(v < 0))
        out[f"frac_{axis}_lt0"] = float(np.mean(v < 0)) if len(v) else np.nan
        out[f"n_{axis}_lt_TP_p25"] = int(np.sum(v < thr25))
        out[f"frac_{axis}_lt_TP_p25"] = float(np.mean(v < thr25)) if len(v) else np.nan
    ax = D[["z_REM", "z_elec", "z_dewet"]].apply(pd.to_numeric, errors="coerce")
    neg = (ax < 0).any(axis=1)
    thr = pd.Series({a: float(tp.loc[a, "p25"]) for a in ["z_REM", "z_elec", "z_dewet"]})
    low = (ax.lt(thr, axis=1)).any(axis=1)
    union = neg | low
    out["n_any_3d_chem_axis_neg"] = int(neg.sum())
    out["frac_any_3d_chem_axis_neg"] = float(neg.mean())
    out["n_any_3d_chem_axis_lt_TP_p25"] = int(low.sum())
    out["frac_any_3d_chem_axis_lt_TP_p25"] = float(low.mean())
    out["n_any_3d_chem_axis_neg_or_lt_TP_p25"] = int(union.sum())
    out["frac_any_3d_chem_axis_neg_or_lt_TP_p25"] = float(union.mean())
    rows.append(out)

out = pd.DataFrame(rows)
out.to_csv(RES / "pool_distortion_v2_vs_rem.csv", index=False)
print(out.T.to_string())
print("wrote", RES / "pool_distortion_v2_vs_rem.csv")
