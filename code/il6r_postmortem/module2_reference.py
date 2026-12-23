# -*- coding: utf-8 -*-
"""Module 2: Boltz-2 external reference quantiles and per-candidate percentiles.

Fixed (2026-12-21):
  - Strictly excludes ABG from UNSEEN_TARGET matching UNSEEN_TARGET_BINARY.
  - Uses portable relative paths inside 02_原始数据/ with zero external dependencies.

Fixed (2026-12-22, target-alias correction):
  - Also excludes the four external target labels that are aliases of dev-seen
    targets (IL-7RA -> IL-7Ra/IL7Ra/il7r; Cn2 -> cn2; AaH I -> aah-i;
    LqhIII -> lqhiii).  Canonical map: 01_provenance/target_alias_map.csv.
  - Clean UNSEEN_TARGET reference is now 2,620 rows: 160 TPs and 2,460 TNs.

Inputs:
  ../02_benchmark_16520/per_complex/dev_static_5350_method_scores.csv
  ../02_benchmark_16520/per_complex/external_5820_method_scores.csv
  results/external_5820_still_rem_scope_p0.csv
  results/il6r_96_master_table.csv
Outputs:
  results/external_boltz2_reference_quantiles.csv
  results/il6r_96_reference_percentiles.csv
  results/subgroup_vs_external_reference_tests.csv
  updates results/il6r_96_master_table.csv with percentile columns
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

EXP = Path(__file__).resolve().parents[1]
RES = EXP / "results"
DATA = EXP.parent
PC_DIR = DATA / "02_benchmark_16520" / "per_complex"

F_dev = pd.read_csv(PC_DIR / "dev_static_5350_method_scores.csv", low_memory=False)
F_ext = pd.read_csv(PC_DIR / "external_5820_method_scores.csv", low_memory=False)
R = pd.read_csv(RES / "external_5820_still_rem_scope_p0.csv", low_memory=False)
M = pd.read_csv(RES / "il6r_96_master_table.csv", encoding="utf-8-sig")

# Merge external STILL-REM component columns onto the external benchmark table
rcols = ["uid", "S_pre", "z_REM", "z_elec", "z_dewet", "z_chem_mean", "S_STILL_REM",
         "S_STILL_REM_uniform", "z_REM_uniform", "z_elec_uniform", "S_loc"]
E = F_ext.merge(R[[c for c in rcols if c in R.columns]], on="uid", how="left", suffixes=("", "_new"))
for c in rcols[1:]:
    if c + "_new" in E.columns:
        E[c] = E[c + "_new"]
        E = E.drop(columns=[c + "_new"])

EXT5 = ["ABG", "BENCHBENCH", "EGFR_R2", "PDBENCH", "SCORPION"]
dev_targets = set(F_dev["target"].astype(str))
ALIAS_PATH = DATA / "01_provenance" / "target_alias_map.csv"
ALIAS = pd.read_csv(ALIAS_PATH, encoding="utf-8-sig")
alias_targets = set(
    ALIAS.loc[ALIAS["excluded_from_unseen"].astype(str).str.lower() == "true", "external_label"]
    .astype(str)
)
E_ext = E[E["cohort"].isin(EXT5)].copy()
E_ext["_label"] = pd.to_numeric(E_ext["label"], errors="coerce")
E_ext = E_ext[E_ext["_label"].notna()].copy()

# Build two reference sets explicitly:
# UNSEEN_TARGET excludes ABG and dev-seen targets, including the four
# case/punctuation aliases documented in target_alias_map.csv.
ref_all = E_ext.copy()
ref_unseen = E_ext[
    (E_ext["cohort"] != "ABG")
    & (~E_ext["target"].astype(str).isin(dev_targets))
    & (~E_ext["target"].astype(str).isin(alias_targets))
].copy()

assert len(ref_all) == 4339, f"Expected 4339 ALL_EXTERNAL rows, got {len(ref_all)}"
assert int((ref_all["_label"] == 1.0).sum()) == 310
assert len(ref_unseen) == 2620, f"Expected 2620 UNSEEN_TARGET rows, got {len(ref_unseen)}"
assert int((ref_unseen["_label"] == 1.0).sum()) == 160
assert int((ref_unseen["_label"] == 0.0).sum()) == 2460

METRICS = ["ipLock", "S_STILL_REM", "S_hot", "S_harm", "S_spec", "S_pre",
           "z_REM", "z_elec", "z_dewet", "ipSAE_min", "ipTM", "STILL_v2"]


def quantile_rows(df, subset_name):
    out = []
    for lab, lab_name in [(1.0, "TP"), (0.0, "TN")]:
        d = df[df["_label"] == lab]
        for m in METRICS:
            v = pd.to_numeric(d[m], errors="coerce").dropna().to_numpy(float)
            if len(v) == 0:
                continue
            q = np.percentile(v, [10, 25, 50, 75, 90])
            out.append(dict(subset=subset_name, label=lab_name, metric=m, n=len(v),
                            p10=q[0], p25=q[1], p50=q[2], p75=q[3], p90=q[4],
                            mean=float(v.mean()), min=float(v.min()), max=float(v.max())))
    return out


rows = quantile_rows(ref_all, "ALL_EXTERNAL") + quantile_rows(ref_unseen, "UNSEEN_TARGET")
Q = pd.DataFrame(rows)
Q.to_csv(RES / "external_boltz2_reference_quantiles.csv", index=False)
print("quantile rows", Q.shape)
print(Q[Q["metric"].isin(["ipLock", "S_STILL_REM", "z_REM", "z_elec", "z_dewet"])].to_string(index=False))

# Empirical percentiles for the 96 candidates vs TP distributions
pct_rows = []
for _, m in M.iterrows():
    out = {"job_id": m["job_id"]}
    for subset_name, ref in [("ALL_EXTERNAL", ref_all), ("UNSEEN_TARGET", ref_unseen)]:
        for metric in METRICS:
            tp = pd.to_numeric(ref[ref["_label"] == 1.0][metric], errors="coerce").dropna().to_numpy(float)
            x = float(m.get(metric, np.nan))
            out[f"pct_vs_{subset_name.lower()}_TP_{metric}"] = (
                float(np.mean(tp <= x)) * 100.0
            ) if np.isfinite(x) and len(tp) else np.nan
    pct_rows.append(out)
PCT = pd.DataFrame(pct_rows)
PCT.to_csv(RES / "il6r_96_reference_percentiles.csv", index=False)

# Drop any previously merged percentile columns on rerun
for c in list(M.columns):
    if c.startswith("pct_vs_") or c in ("subgroup", "group", "group_primary"):
        M = M.drop(columns=[c])
M["group_primary"] = np.where((M["batch"] == "batch1") & (M["binder_class"] == "VHH"), "Batch1_VHH",
                      np.where((M["batch"] == "batch1") & (M["binder_class"] == "miniprotein"), "Batch1_MiniProtein",
                      np.where(M["batch"] == "batch2", "Batch2_VHH_all", "Other")))
SUBGROUP_MASKS = {
    "Batch1_VHH": (M["batch"] == "batch1") & (M["binder_class"] == "VHH"),
    "Batch1_MiniProtein": (M["batch"] == "batch1") & (M["binder_class"] == "miniprotein"),
    "Batch2_VHH_all": (M["batch"] == "batch2"),
    "Batch2_VHH_expr": (M["batch"] == "batch2") & (M["expressed_bool"] == True),
}
test_rows = []
for sg, mask in SUBGROUP_MASKS.items():
    D = M[mask]
    for metric in METRICS:
        x = pd.to_numeric(D[metric], errors="coerce").dropna().to_numpy(float)
        if len(x) < 2:
            continue
        for lab, lab_name in [(1.0, "UNSEEN_TP"), (0.0, "UNSEEN_TN")]:
            y = pd.to_numeric(ref_unseen[ref_unseen["_label"] == lab][metric], errors="coerce").dropna().to_numpy(float)
            if len(y) < 2:
                continue
            try:
                p = float(mannwhitneyu(x, y, alternative="two-sided", method="auto").pvalue)
            except Exception:
                p = np.nan
            delta = float(np.sign(x[:, None] - y[None, :]).mean())
            test_rows.append(dict(subgroup=sg, metric=metric, reference=lab_name,
                                  n_sub=len(x), n_ref=len(y),
                                  sub_median=float(np.median(x)), ref_median=float(np.median(y)),
                                  cliffs_delta=delta, mannwhitney_p=p))
T = pd.DataFrame(test_rows)
T["p_bh"] = np.nan
for (sg, ref), idx in T.groupby(["subgroup", "reference"]).groups.items():
    idx = list(idx)
    pv = T.loc[idx, "mannwhitney_p"].to_numpy(float)
    order = np.argsort(pv)
    q = np.empty_like(pv)
    m = len(pv)
    prev = 1.0
    for rank, oi in enumerate(order[::-1], start=1):
        val = pv[oi] * m / (m - rank + 1)
        prev = min(prev, val)
        q[oi] = prev
    T.loc[idx, "p_bh"] = q
T.to_csv(RES / "subgroup_vs_external_reference_tests.csv", index=False)

# Merge percentiles into master table
M = M.merge(PCT, on="job_id", how="left")
M.to_csv(RES / "il6r_96_master_table.csv", index=False)
print("wrote master with clean n=160 percentiles", M.shape)
print("subgroup tests", T.shape)
