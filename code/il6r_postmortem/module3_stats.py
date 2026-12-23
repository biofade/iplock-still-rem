# -*- coding: utf-8 -*-
"""Module 3 statistics: ddG-rank audit and high-iPTM (n=16) / MiniProtein vs clean external UNSEEN TP (n=160).

Fixed (2026-12-21):
  - Strictly excludes ABG from external UNSEEN TP (matching UNSEEN_TARGET_BINARY).
  - Uses updated n_group = 16 high-iPTM zero-hit set (including b2_47).
  - Uses portable relative paths inside 02_原始数据/.

Fixed (2026-12-22, target-alias correction):
  - Also excludes the four dev-seen target aliases documented in
    01_provenance/target_alias_map.csv; n_ref is now 160.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu

EXP = Path(__file__).resolve().parents[1]
RES = EXP / "results"
DATA = EXP.parent
PC_DIR = DATA / "02_benchmark_16520" / "per_complex"

M = pd.read_csv(RES / "il6r_96_master_table.csv", encoding="utf-8-sig")
F_dev = pd.read_csv(PC_DIR / "dev_static_5350_method_scores.csv", low_memory=False)
F_ext = pd.read_csv(PC_DIR / "external_5820_method_scores.csv", low_memory=False)
R = pd.read_csv(RES / "external_5820_still_rem_scope_p0.csv", low_memory=False)
X = pd.read_csv(RES / "external_unseen_tp_extras.csv", low_memory=False)

# External UNSEEN TP feature frame (strictly excluding ABG)
EXT5 = ["ABG", "BENCHBENCH", "EGFR_R2", "PDBENCH", "SCORPION"]
dev_targets = set(F_dev["target"].astype(str))
ALIAS_PATH = DATA / "01_provenance" / "target_alias_map.csv"
ALIAS = pd.read_csv(ALIAS_PATH, encoding="utf-8-sig")
alias_targets = set(
    ALIAS.loc[ALIAS["excluded_from_unseen"].astype(str).str.lower() == "true", "external_label"]
    .astype(str)
)
EXT = F_ext[(F_ext["cohort"].isin(EXT5)) &
            (F_ext["cohort"] != "ABG") &
            (pd.to_numeric(F_ext["label"], errors="coerce") == 1.0)].copy()
EXT = EXT[~EXT["target"].astype(str).isin(dev_targets)].copy()
EXT = EXT[~EXT["target"].astype(str).isin(alias_targets)].copy()
assert len(EXT) == 160, f"Expected 160 clean UNSEEN_TARGET TPs, got {len(EXT)}"

Rcols = ["uid", "S_pre", "z_REM", "z_elec", "z_dewet", "z_chem_mean", "S_STILL_REM", "S_loc"]
EXT = EXT.merge(R[[c for c in Rcols if c in R.columns]], on="uid", how="left", suffixes=("", "_rem"))
for c in Rcols[1:]:
    if c + "_rem" in EXT.columns:
        EXT[c] = EXT[c + "_rem"]
        EXT = EXT.drop(columns=[c + "_rem"])
EXT = EXT.merge(X, on="uid", how="left", suffixes=("", "_extra"))
EXT["S_bt_minus_S_tb"] = pd.to_numeric(EXT["S_bt"], errors="coerce") - pd.to_numeric(EXT["S_tb"], errors="coerce")
assert EXT["iptm_asym"].notna().sum() == 160, f"Expected 160 non-null iptm_asym, got {EXT['iptm_asym'].notna().sum()}"
EXT.to_csv(RES / "external_unseen_tp_features.csv", index=False)

# ---- ddG rank audit ----
ddg_rows = []
for grp, mask in [("Batch1_VHH30", (M["batch"] == "batch1") & (M["binder_class"] == "VHH")),
                  ("Batch1_MiniProtein18", (M["batch"] == "batch1") & (M["binder_class"] == "miniprotein"))]:
    D = M[mask].copy()
    D["ddg_rank"] = pd.to_numeric(D["ddg_rank"], errors="coerce")
    for metric in ["ipTM", "ipSAE_min", "ipLock", "S_STILL_REM", "STILL_v2_all96",
                   "S_hot", "S_harm", "S_spec", "S_pre", "z_REM", "z_elec", "z_dewet"]:
        x = D["ddg_rank"].to_numpy(float)
        y = pd.to_numeric(D[metric], errors="coerce").to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() >= 3 and np.std(x[ok]) > 0 and np.std(y[ok]) > 0:
            rho, p = spearmanr(x[ok], y[ok])
        else:
            rho, p = np.nan, np.nan
        ddg_rows.append(dict(group=grp, metric=metric, n=int(ok.sum()),
                             spearman_rho=float(rho), p_value=float(p)))
Ddg = pd.DataFrame(ddg_rows)
Ddg.to_csv(RES / "ddg_rank_audit_batch1.csv", index=False)

# ---- group vs external UNSEEN TP tests (n_group=16, n_ref=160) ----
TEST_METRICS = ["S_bt_minus_S_tb", "iptm_asym", "S_hot", "S_harm", "S_spec", "S_pre",
                "ipLock", "S_STILL_REM", "z_REM", "z_elec", "z_dewet",
                "n_unsat_buried_polar", "n_unsat_buried_charged", "n_buried_polar",
                "wrap_hbond_term", "n_interface_salt_bridges_res_pairs",
                "n_interface_salt_bridges_atom_pairs", "interface_hbonds"]


def cliffs_delta(x, y):
    return float(np.sign(x[:, None] - y[None, :]).mean())


def tests(group_name, D):
    out = []
    for metric in TEST_METRICS:
        x = pd.to_numeric(D[metric], errors="coerce").dropna().to_numpy(float)
        y = pd.to_numeric(EXT[metric], errors="coerce").dropna().to_numpy(float)
        if len(x) < 2 or len(y) < 2:
            continue
        p = float(mannwhitneyu(x, y, alternative="two-sided", method="auto").pvalue)
        out.append(dict(group=group_name, metric=metric, n_group=len(x), n_ref=len(y),
                        group_median=float(np.median(x)), ref_median=float(np.median(y)),
                        cliffs_delta=cliffs_delta(x, y), mannwhitney_p=p))
    return out


high = M[M["high_iptm_zero_hit"] == True]
mini = M[(M["batch"] == "batch1") & (M["binder_class"] == "miniprotein")]
assert len(high) == 16, f"Expected 16 high_iptm_zero_hit designs, got {len(high)}"
rows = tests("High_iPTM_ZeroHit", high) + tests("Batch1_MiniProtein", mini)
T = pd.DataFrame(rows)
T["p_bh"] = np.nan
for g, idx in T.groupby("group").groups.items():
    idx = list(idx)
    pv = T.loc[idx, "mannwhitney_p"].to_numpy(float)
    order = np.argsort(pv)
    m = len(pv)
    prev = 1.0
    q = np.empty_like(pv)
    for rank, oi in enumerate(order[::-1], start=1):
        val = pv[oi] * m / (m - rank + 1)
        prev = min(prev, val)
        q[oi] = prev
    T.loc[idx, "p_bh"] = q
T.to_csv(RES / "high_iptm_and_miniprotein_vs_external_tests.csv", index=False)

print("High-iPTM (n=16) vs clean external UNSEEN TP (n=160):")
print(T[T["group"] == "High_iPTM_ZeroHit"][["metric", "n_group", "n_ref", "group_median", "ref_median", "cliffs_delta", "mannwhitney_p", "p_bh"]].to_string(index=False))
