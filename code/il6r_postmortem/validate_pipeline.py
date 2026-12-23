# -*- coding: utf-8 -*-
"""Validate that our re-used feature extraction matches the frozen main benchmark.

Run with the galatea venv Python (numpy/scipy/pandas/Bio) + gemmi target dir.
"""
import sys, math, json
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, r"D:\dsh\cache\tmp\il6r_postmortem_deps")
sys.path.insert(0, r"D:\dsh\work\still_v7")
sys.path.insert(0, r"D:\dsh\downloads\STILL_V6\code")
sys.path.insert(0, r"D:\dsh\downloads\frozen_baselines\code")
sys.path.insert(0, r"D:\dsh\downloads\STILL_REM\code")
sys.path.insert(0, r"D:\dsh\downloads\STILL_HEAD_EXACT\code")

import still_v7_core as v7
import still_v6_core as v6
import v9_features as v9
import still_v7_mfeatures as mf
import baselines_core as bc
from still_rem_core import parse_and_score, load_p0

WORK = Path(r"D:\dsh\work\paper_bundle")
ROOT = Path(r"D:\dsh\downloads")
F = pd.read_pickle(WORK / "base_scores.pkl")
R = pd.read_csv(ROOT / "STILL_REM" / "still_rem_all_scores.csv", low_memory=False)
p0_target = load_p0(ROOT / "STILL_REM" / "p0_target_surface.csv")


def prep_rec(r):
    r = dict(r)
    for k in ["plddt_path", "confidence_path", "binder_seq", "target_seq", "pae_format"]:
        v = r.get(k)
        if v is None or (isinstance(v, float) and math.isnan(v)) or str(v) in ("nan", "None", ""):
            r[k] = None if k != "pae_format" else "npz"
    return r


def compute_features(rec):
    rec = prep_rec(rec)
    p = v7.parse_complex(rec, {}, mode=str(rec.get("mode", "static")))
    a = v6.compute_gap(p)
    b = v7.compute_gap_v7(p)
    c = v9.compute_extras(p)
    m = mf.m_complex(p)
    prep = mf.prepare_core(p)
    W = 1.0 / (1.0 + (prep["sym"] / 8.0) ** 2)
    sv = np.linalg.svd(W, compute_uv=False)
    m1a8 = float(sv[0]) if len(sv) else 0.0
    S_bt = float(b["S_bt"]); S_tb = float(b["S_tb"])
    S_harm = 2.0 * S_bt * S_tb / (S_bt + S_tb + 1e-8)
    S_hot = 1.0 / (1.0 + (float(c["E_hot_depth"]) / 3.0) ** 2)
    S_spec = m1a8 / (m1a8 + 6.0)
    Psi0 = (math.log(S_harm + 0.05) + math.log(S_hot + 0.05) + math.log(S_spec + 0.05)) / 3.0
    feats = {
        "S_bt": S_bt, "S_tb": S_tb, "S_harm": S_harm, "S_hot": S_hot, "S_spec": S_spec,
        "Psi0": Psi0, "E_hot_depth": float(c["E_hot_depth"]),
        "M1a_sigma1_8": m1a8, "M1a_sigma1_5": float(m.get("M1a_sigma1", np.nan)),
        "P1_trap_v6": float(a.get("x1", np.nan)), "x4": float(b.get("x4", np.nan)),
        "u_elec": float(b.get("u_elec", np.nan)), "u_kon": float(b.get("u_kon", np.nan)),
        "u_koff_smooth": float(b.get("u_koff_smooth", np.nan)),
        "n_bb": float(b.get("n_bb", np.nan)),
        "M6_elec_comp": float(m.get("M6_elec_comp", np.nan)),
        "E_hyd": float(b.get("E_hyd", np.nan)), "E_pol": float(b.get("E_pol", np.nan)),
        "E_trap_raw": float(b.get("E_hyd", np.nan)) + 2.0 * float(b.get("E_pol", np.nan)),
        "nB": int(p.nB), "nT": int(p.nT),
    }
    base = bc.compute_baselines(p, rec.get("confidence_path"))
    rem = parse_and_score(rec, p0_target, p0_uniform=True)
    return feats, base, rem


print("base rows", F.shape)
ext = F[F["subset"] == "external"].head(8)
for i, row in ext.iterrows():
    rec = row.to_dict()
    try:
        feats, base, rem = compute_features(rec)
    except Exception as e:
        print("ERR", row["uid"], type(e).__name__, e)
        continue
    print("=== uid", row["uid"], row["cohort"], row["target"])
    checks = {
        "S_bt": row["S_bt"], "S_tb": row["S_tb"], "S_harm": row["S_harm"], "S_hot": row["S_hot"],
        "S_spec": row["S_spec"], "Psi0": row["Psi0"],
        "M1a_sigma1_8": row["M1a_sigma1_8"], "P1_trap_v6": row["P1_trap_v6"], "x4": row["x4"],
        "n_bb": row["n_bb"], "M6_elec_comp": row["M6_elec_comp"],
        "ipSAE_min": row["ipSAE_min"], "ipSAE_max": row["ipSAE_max"],
        "pDockQ": row["pDockQ"], "pDockQ2": row["pDockQ2"], "interface_contacts_8A": row["interface_contacts_8A"],
        "interface_hbonds": row["interface_hbonds"], "dSASA": row["dSASA"],
    }
    bad = []
    for k, v in checks.items():
        got = feats.get(k, base.get(k, np.nan))
        if got is None or (isinstance(got, float) and math.isnan(got)):
            continue
        try:
            if abs(float(got) - float(v)) > 1e-4 * max(1.0, abs(float(v))):
                bad.append((k, got, v))
        except Exception:
            pass
    print("mismatch", bad if bad else "NONE")
    rr = R[R["uid"] == row["uid"]]
    if len(rr):
        r0 = rr.iloc[0]
        for k in ["S_pre", "z_REM", "z_elec", "z_dewet", "S_STILL_REM", "S_STILL_REM_uniform", "S_loc"]:
            if k in r0:
                print("  rem", k, "got", rem.get(k, np.nan), "stored", r0[k])
