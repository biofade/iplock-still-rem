# -*- coding: utf-8 -*-
"""Module 1: add sequence chemistry + pool-specific frozen STILL v2.0 to raw features.

Input:  results/il6r_96_raw_features.csv
Output: results/il6r_96_master_table.csv
"""
import sys, json, math, re
from pathlib import Path
import numpy as np
import pandas as pd
from Bio.SeqUtils.IsoelectricPoint import IsoelectricPoint
from Bio.SeqUtils.ProtParam import ProteinAnalysis

sys.path.insert(0, r"D:\dsh\work\still_v7")
sys.path.insert(0, r"D:\dsh\downloads\STILL_HEAD_EXACT\code")
import build_exact_head_frozen as beh

COFOLD = Path(r"D:\dsh\downloads\IL6R_cofold_2026-12-19")
EXP = Path(r"D:\dsh\downloads\paper3_supplement_experiments\exp5_il6r_postmortem")
RES = EXP / "results"
EX = Path(r"D:\dsh\downloads\STILL_HEAD_EXACT")

raw = pd.read_csv(RES / "il6r_96_raw_features.csv", encoding="utf-8-sig")
man = pd.read_csv(COFOLD / "manifest.csv", encoding="utf-8-sig")
priors = json.loads((EX / "exact_head_priors.json").read_text())


def scaffold_type(seq, cls):
    if cls == "miniprotein":
        return "MiniProtein"
    if seq.startswith("QLVES"):
        return "QLVES"
    if "SSQGT" in seq:
        return "VH_like_SSQGT"
    if "QEREFVA" in seq:
        return "VHH_WFR_QEREFVA"
    if "KGRELVA" in seq:
        return "VHH_WFR_KGRELVA"
    return "Other_VHH"


def parse_kd(v):
    if v is None:
        return np.nan, "blank"
    s = str(v).strip()
    if s == "" or s.lower() in ("nan", "none"):
        return np.nan, "blank"
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", s.replace(",", ""))
    if not m:
        return np.nan, "blank"
    val = float(m.group(1))
    if val == 0:
        return 0.0, "zero"
    return val, "positive"


seq_rows = []
for _, m in man.iterrows():
    seq = m["sequence"]
    ipt = IsoelectricPoint(seq)
    pi = float(ipt.pi())
    q74 = float(ipt.charge_at_pH(7.4))
    arom = 100.0 * sum(seq.count(x) for x in "FWY") / len(seq)
    gravy = float(ProteinAnalysis(seq).gravy())
    sc = scaffold_type(seq, m["binder_class"])
    ddg = np.nan
    if m["structure_filename"]:
        mm = re.search(r"ddg_rank_(\d+)", str(m["structure_filename"]))
        if mm:
            ddg = int(mm.group(1))
    kd_uM, kd_status = parse_kd(m["kd_raw"])
    expr = m["expressed"]
    if str(expr).strip().lower() == "true":
        expr_bool = True
    elif str(expr).strip().lower() == "false":
        expr_bool = False
    else:
        expr_bool = np.nan
    seq_rows.append({
        "job_id": m["job_id"], "pI": pi, "net_q_pH7.4": q74,
        "arom_pct": arom, "GRAVY": gravy, "scaffold_type": sc,
        "has_W103_WGQGT": bool("WGQGT" in seq), "cys_count": int(seq.count("C")),
        "ddg_rank": ddg, "kd_uM": kd_uM, "kd_status": kd_status,
        "expressed_bool": expr_bool,
    })
seqdf = pd.DataFrame(seq_rows)

# ---- Exact-head frozen STILL v2.0, computed independently per requested pool
base = raw[["job_id", "batch", "binder_class", "S_bt", "S_tb", "E_hot_depth", "M1a_sigma1_8",
            "P1_trap_v6", "u_elec", "u_kon", "u_koff_smooth", "x4", "M6_elec_comp", "n_bb"]].copy()
base["uid"] = base["job_id"]
base["cohort"] = "IL6R"
base["target"] = "IL6R"
base["mode"] = "static"
pooldfs = {}
pooldfs["all96"] = base.copy()
pooldfs["b1_all48"] = base[base["batch"] == "batch1"].copy()
pooldfs["b1_vhh30"] = base[(base["batch"] == "batch1") & (base["binder_class"] == "VHH")].copy()
pooldfs["b1_mini18"] = base[(base["batch"] == "batch1") & (base["binder_class"] == "miniprotein")].copy()
pooldfs["b2_vhh48"] = base[base["batch"] == "batch2"].copy()

pool_cols = {}
for pname, d in pooldfs.items():
    d = d.reset_index(drop=True)
    E = beh.derive_base(d)
    E = beh.compute_p3(E, priors)
    E = beh.compute_outer(E, priors)
    E = beh.compute_final(E, priors)
    E["STILL_v2"] = (0.75 * E["Z0"] + 0.25 * 0.5 * (E["z_A"] + E["z_B"])
                     - 0.5 * np.tanh(E["n_bb"] / 2.0))
    for col in ["Z0", "z_A", "z_B", "STILL_v2"]:
        pool_cols[f"{col}_{pname}"] = E.set_index("job_id")[col]
    print("pool", pname, "N", len(E), "STILL_v2 median", float(E["STILL_v2"].median()),
          "min", float(E["STILL_v2"].min()), "max", float(E["STILL_v2"].max()))
pool_df = pd.DataFrame(pool_cols)
pool_df.index.name = "job_id"
pool_df = pool_df.reset_index()

master = raw.merge(seqdf, on="job_id", how="left").merge(pool_df, on="job_id", how="left")
master["STILL_v2"] = master["STILL_v2_all96"]
master["n_clashes"] = master["n_clashes_crosschain"]
master["target"] = "IL6R"
master.to_csv(RES / "il6r_96_master_table.csv", index=False)
print("wrote", RES / "il6r_96_master_table.csv", master.shape)
print(master[["job_id", "STILL_v2_all96", "STILL_v2_b1_all48", "STILL_v2_b1_vhh30",
              "STILL_v2_b1_mini18", "STILL_v2_b2_vhh48", "S_STILL_REM",
              "S_STILL_REM_uniform", "ipLock"]].head(10).to_string(index=False))
