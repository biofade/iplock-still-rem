# -*- coding: utf-8 -*-
"""Module 1 raw feature extraction for the 96 IL6R co-folds.

Re-uses the exact frozen main-benchmark feature implementations:
  - still_v7_core / still_v6_core / v9_features / still_v7_mfeatures / baselines_core
  - still_rem_core (STILL-REM, independent p0 + uniform p0)
  - exact STILL-Head raw features (S_hot, S_harm, S_spec, n_bb, P1_trap_v6, M6_elec_comp, ...)

Output: results/il6r_96_raw_features.csv
"""
import sys, json, math, time
from pathlib import Path
import numpy as np
import pandas as pd

DEPS = r"D:\dsh\cache\tmp\il6r_postmortem_deps"
sys.path.insert(0, DEPS)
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

COFOLD = Path(r"D:\dsh\downloads\IL6R_cofold_2026-12-19")
EXP = Path(r"D:\dsh\downloads\paper3_supplement_experiments\exp5_il6r_postmortem")
RES = EXP / "results"
RESULTS = COFOLD / "boltz_results"
P0_INDEP = Path(r"D:\dsh\downloads\paper3_supplement_experiments\exp1_still_rem_final\results\p0_independent_surface.csv")
P0_TARGET = Path(r"D:\dsh\downloads\STILL_REM\p0_target_surface.csv")

manifest = pd.read_csv(COFOLD / "manifest.csv", encoding="utf-8-sig")
prev_summary = {}
p_prev = COFOLD / "analysis" / "summary_full.csv"
if p_prev.exists():
    for r in pd.read_csv(p_prev, encoding="utf-8-sig").to_dict("records"):
        prev_summary[r["job_id"]] = r

p0_independent = load_p0(P0_INDEP)
p0_target = load_p0(P0_TARGET)

def prep_rec(r):
    r = dict(r)
    for k in ["plddt_path", "confidence_path", "binder_seq", "target_seq", "pae_format"]:
        v = r.get(k)
        if v is None or (isinstance(v, float) and math.isnan(v)) or str(v) in ("nan", "None", ""):
            r[k] = None if k != "pae_format" else "npz"
    return r

def rec_for_row(row):
    job = row["job_id"]
    d = RESULTS / job
    return {
        "uid": job, "design_id": job, "job_id": job, "mode": "static",
        "subset": "il6r", "cohort": "IL6R", "target": "IL6R",
        "cif": str(d / f"{job}_model_0.cif"),
        "pae": str(d / f"pae_{job}_model_0.npz"),
        "pae_format": "npz",
        "plddt_path": str(d / f"plddt_{job}_model_0.npz"),
        "confidence_path": str(d / f"confidence_{job}_model_0.json"),
        "binder_seq": row["sequence"], "target_seq": row["target_sequence"],
    }

def atom_extra_stats(p, rem):
    """Atom-level white-box dewetting diagnostics (same field as STILL-REM z_dewet)."""
    nB, nT = p.nB, p.nT
    pae = np.asarray(p.pae, float)
    pld = np.asarray(p.plddt[:nB], float)
    Eintra = pae[:nB, :nB]
    d0 = float(v6.calc_d0(np.asarray([nB], float))[0])
    r_raw = np.mean(1.0 / (1.0 + (Eintra / max(d0, 1e-8)) ** 2), axis=1)
    sym = 0.5 * (pae[:nB, nB:] + pae[nB:, :nB].T)
    p_var = (np.sqrt(np.maximum(pld[:, None] * r_raw[:, None], 0.0)) /
             (1.0 + (sym / 8.0) ** 2)).astype(float)
    cbB = np.vstack([c.cb for c in p.binder]).astype(float)
    cbT = np.vstack([c.cb for c in p.target]).astype(float)
    d = np.linalg.norm(cbB[:, None, :] - cbT[None, :, :], axis=2)
    c_meso = (1.0 / (1.0 + np.exp((d - 8.0) / 1.0))).astype(float)
    qmat = p_var * c_meso
    qb = qmat.max(axis=1) if qmat.size else np.zeros(nB)
    qt = qmat.max(axis=0) if qmat.size else np.zeros(nT)
    # atom arrays (same convention as still_rem_core._atom_arrays)
    xB = np.vstack([c.coords for c in p.binder])
    xT = np.vstack([c.coords for c in p.target])
    chB = np.vstack([c.channels for c in p.binder])
    chT = np.vstack([c.channels for c in p.target])
    qB = np.concatenate([c.charges for c in p.binder])
    qT = np.concatenate([c.charges for c in p.target])
    resB, resT, namesB, namesT = [], [], [], []
    off = 0
    for c in p.binder:
        resB.append(c.residx + off); namesB.extend(c.resnames); off += c.n_res
    off = 0
    for c in p.target:
        resT.append(c.residx + off); namesT.extend(c.resnames); off += c.n_res
    resB = np.concatenate(resB) if resB else np.zeros(0, int)
    resT = np.concatenate(resT) if resT else np.zeros(0, int)
    nB_at = len(xB)
    x = np.vstack([xB, xT]); ch = np.vstack([chB, chT])
    qa = np.concatenate([qB, qT])
    res = np.concatenate([resB, resT + p.nB])
    names = namesB + namesT
    don = ch[:, v6.CH_DON] > 0.5; acc = ch[:, v6.CH_ACC] > 0.5
    polar = don | acc | (ch[:, v6.CH_POS] > 0.5) | (ch[:, v6.CH_NEG] > 0.5)
    charged = (ch[:, v6.CH_POS] > 0.5) | (ch[:, v6.CH_NEG] > 0.5)
    tilde = np.zeros(len(x))
    tilde[:nB_at] = qb[resB]
    tilde[nB_at:] = qt[resT]
    from scipy.spatial import cKDTree
    tree = cKDTree(x)
    pairs = tree.query_pairs(3.8, output_type="ndarray")
    s = np.zeros(len(x))
    if len(pairs):
        ia, ib = pairs[:, 0], pairs[:, 1]
        dd = np.linalg.norm(x[ia] - x[ib], axis=1)
        m = (dd >= 2.4) & (dd <= 3.8) & polar[ia] & polar[ib] & (
            (don[ia] & acc[ib]) | (acc[ia] & don[ib]))
        ia2, ib2, d2 = ia[m], ib[m], dd[m]
        w = np.exp(-((d2 - 3.0) / 0.8) ** 2)
        np.add.at(s, ia2, w); np.add.at(s, ib2, w)
    s = np.minimum(s, 1.0)
    unsat = (1.0 - s) > 0.5
    out = {}
    for thr, tag in [(0.25, "t025"), (0.5, "t05")]:
        b = tilde > thr
        out[f"n_buried_polar_{tag}"] = int(np.sum(b & polar))
        out[f"n_unsat_buried_polar_{tag}"] = int(np.sum(b & polar & unsat))
        out[f"n_buried_charged_{tag}"] = int(np.sum(b & charged))
        out[f"n_unsat_buried_charged_{tag}"] = int(np.sum(b & charged & unsat))
    out["n_unsat_buried_polar"] = out["n_unsat_buried_polar_t025"]
    out["n_unsat_buried_charged"] = out["n_unsat_buried_charged_t025"]
    out["n_buried_polar"] = out["n_buried_polar_t025"]
    out["n_buried_charged"] = out["n_buried_charged_t025"]
    out["wrap_hbond_term"] = float(rem.get("dew_pos", np.nan))
    out["dew_neg"] = float(rem.get("dew_neg", np.nan))
    out["dew_denom"] = float(rem.get("dew_denom", np.nan))
    # interface salt bridges: cross-chain Arg/Lys positive atoms vs Asp/Glu negative atoms < 4.0 A
    resnames_atom = []
    for c in p.binder:
        for ri in range(c.n_res):
            resnames_atom.extend([c.resnames[ri]] * int(np.sum(c.residx == ri)))
    for c in p.target:
        for ri in range(c.n_res):
            resnames_atom.extend([c.resnames[ri]] * int(np.sum(c.residx == ri)))
    pos_atom = np.array([(q > 0) and (rn in ("ARG", "LYS")) for q, rn in zip(qa, resnames_atom)])
    neg_atom = np.array([(q < 0) and (rn in ("ASP", "GLU")) for q, rn in zip(qa, resnames_atom)])
    salt_atom_pairs = 0
    salt_res_pairs = set()
    if pos_atom.any() and neg_atom.any():
        treeB = cKDTree(xB)
        treeT = cKDTree(xT)
        sd = treeB.sparse_distance_matrix(treeT, 4.0, output_type="coo_matrix")
        ib = np.asarray(sd.row, int); it = np.asarray(sd.col, int); rr = np.asarray(sd.data, float)
        for i, j, r_ij in zip(ib, it, rr):
            if r_ij <= 0:
                continue
            if (pos_atom[i] and neg_atom[nB_at + j]) or (neg_atom[i] and pos_atom[nB_at + j]):
                salt_atom_pairs += 1
                salt_res_pairs.add((int(resB[i]), int(resT[j])))
    out["n_interface_salt_bridges_atom_pairs"] = int(salt_atom_pairs)
    out["n_interface_salt_bridges_res_pairs"] = int(len(salt_res_pairs))
    return out

rows = []
t0 = time.time()
for i, row in manifest.iterrows():
    job = row["job_id"]
    rec = rec_for_row(row)
    try:
        recp = prep_rec(rec)
        p7 = v7.parse_complex(recp, {}, mode="static")
        a = v6.compute_gap(p7)
        b = v7.compute_gap_v7(p7)
        c = v9.compute_extras(p7)
        m = mf.m_complex(p7)
        prep = mf.prepare_core(p7)
        W = 1.0 / (1.0 + (prep["sym"] / 8.0) ** 2)
        sv = np.linalg.svd(W, compute_uv=False)
        m1a8 = float(sv[0]) if len(sv) else 0.0
        S_bt = float(b["S_bt"]); S_tb = float(b["S_tb"])
        S_harm = 2.0 * S_bt * S_tb / (S_bt + S_tb + 1e-8)
        S_hot = 1.0 / (1.0 + (float(c["E_hot_depth"]) / 3.0) ** 2)
        S_spec = m1a8 / (m1a8 + 6.0)
        Psi0 = (math.log(S_harm + 0.05) + math.log(S_hot + 0.05) + math.log(S_spec + 0.05)) / 3.0
        base = bc.compute_baselines(p7, recp.get("confidence_path"))
        p6 = v6.parse_complex(recp, {}, mode="static")
        # rec features required by STILL-REM
        rec_rem = dict(recp)
        rec_rem.update(S_bt=S_bt, S_tb=S_tb, S_harm=S_harm, S_hot=S_hot, S_spec=S_spec,
                       Psi0=Psi0, n_bb=float(b["n_bb"]), E_hot_depth=float(c["E_hot_depth"]))
        rem = parse_and_score(rec_rem, p0_independent, p0_uniform=True)
        extra = atom_extra_stats(p6, rem)
        conf = json.loads(Path(rec["confidence_path"]).read_text())
        pair = conf.get("pair_chains_iptm", {})
        b2t = (pair.get("0", {}) or {}).get("1")
        t2b = (pair.get("1", {}) or {}).get("0")
        prev = prev_summary.get(job, {})
        out = {
            "job_id": job, "batch": row["batch"], "name": row["name"],
            "binder_class": row["binder_class"], "sequence": row["sequence"],
            "length": len(row["sequence"]), "kd_raw": row["kd_raw"],
            "expressed": row["expressed"], "structure_filename": row["structure_filename"],
            "S_bt": S_bt, "S_tb": S_tb, "S_bt_minus_S_tb": S_bt - S_tb,
            "S_harm": S_harm, "S_hot": S_hot, "S_spec": S_spec, "sigma1": m1a8,
            "M1a_sigma1_5": float(m.get("M1a_sigma1", np.nan)),
            "Psi0": Psi0, "ipLock": Psi0,
            "E_hot_depth": float(c["E_hot_depth"]),
            "E_trap_raw": float(b.get("E_hyd", np.nan)) + 2.0 * float(b.get("E_pol", np.nan)),
            "E_hyd_raw": float(b.get("E_hyd", np.nan)), "E_polar_raw": float(b.get("E_pol", np.nan)),
            "P1_trap_v6": float(a.get("x1", np.nan)), "M1a_sigma1_8": m1a8,
            "x4": float(b.get("x4", np.nan)),
            "u_elec": float(b.get("u_elec", np.nan)), "u_kon": float(b.get("u_kon", np.nan)),
            "u_koff_smooth": float(b.get("u_koff_smooth", np.nan)),
            "M6_elec_comp": float(m.get("M6_elec_comp", np.nan)),
            "n_bb": float(b.get("n_bb", np.nan)),
            "n_if_cb8": int(base.get("n_if_cb8", 0)),
            "n_clashes_crosschain": -float(base.get("neg_clash_count", 0.0)),
            "n_clashes_1p5A_galatea": float(prev.get("n_clashes", np.nan)) if prev else np.nan,
            "interface_hbonds": int(base.get("interface_hbonds", 0)),
            "ipSAE_min": float(base.get("ipSAE_min", np.nan)),
            "ipSAE_max": float(base.get("ipSAE_max", np.nan)),
            "neg_min_pAE": float(base.get("neg_min_pAE", np.nan)),
            "neg_pAE_interaction": float(base.get("neg_pAE_interaction", np.nan)),
            "binder_pLDDT": float(base.get("binder_pLDDT", np.nan)),
            "interface_pLDDT": float(base.get("interface_pLDDT", np.nan)),
            "pDockQ": float(base.get("pDockQ", np.nan)),
            "pDockQ2": float(base.get("pDockQ2", np.nan)),
            "dSASA": float(base.get("dSASA", np.nan)),
            "interface_contacts_8A": int(base.get("interface_contacts_8A", 0)),
            "ipTM": float(base.get("ipTM", np.nan)),
            "ptm": float(base.get("ptm", np.nan)),
            "confidence_score": float(base.get("confidence_score", np.nan)),
            "ranking_confidence": float(base.get("ranking_confidence", np.nan)),
            "binder_to_target_iptm": b2t, "target_to_binder_iptm": t2b,
            "iptm_asym": (b2t - t2b) if (b2t is not None and t2b is not None) else np.nan,
            "complex_plddt": conf.get("complex_plddt"),
            "complex_iplddt": conf.get("complex_iplddt"),
            "S_pre": rem.get("S_pre"), "S_pre_sym": rem.get("S_pre_sym"),
            "S_loc": rem.get("S_loc"), "S_loc_sym": rem.get("S_loc_sym"),
            "z_REM": rem.get("z_REM"), "z_elec": rem.get("z_elec"), "z_dewet": rem.get("z_dewet"),
            "z_chem_mean": rem.get("z_chem_mean"),
            "S_STILL_REM": rem.get("S_STILL_REM"),
            "S_STILL_REM_uniform": rem.get("S_STILL_REM_uniform"),
            "S_STILL_REM_sym": rem.get("S_STILL_REM_sym"),
            "z_REM_uniform": rem.get("z_REM_uniform"), "z_elec_uniform": rem.get("z_elec_uniform"),
            "z_chem_mean_uniform": (float(2*math.asinh(rem.get("z_REM_uniform", np.nan)/2)) +
                                     float(2*math.asinh(rem.get("z_elec_uniform", np.nan)/2)) +
                                     float(2*math.asinh(rem.get("z_dewet", np.nan)/2))) / 3.0
                                    if np.isfinite(rem.get("z_REM_uniform", np.nan)) else np.nan,
            "r_intra_mean": rem.get("r_intra_mean"),
            "r_intra_sym_mean": rem.get("r_intra_sym_mean"),
            "w_sum": rem.get("w_sum"), "pvar_sum": rem.get("pvar_sum"),
            "sum_c": rem.get("sum_c"),
            "mapping_ok": rem.get("mapping_ok"), "pae_mode": rem.get("pae_mode"),
            "ok": True, "error": "",
        }
        out.update(extra)
        rows.append(out)
    except Exception as e:
        rows.append({"job_id": job, "batch": row["batch"], "name": row["name"],
                     "binder_class": row["binder_class"], "ok": False,
                     "error": f"{type(e).__name__}: {e}"})
    if (i + 1) % 10 == 0:
        print(f"{i+1}/96 elapsed {time.time()-t0:.1f}s", flush=True)

df = pd.DataFrame(rows)
df.to_csv(RES / "il6r_96_raw_features.csv", index=False)
print("wrote", RES / "il6r_96_raw_features.csv", df.shape, "errors", int((~df["ok"].astype(bool)).sum()), flush=True)
if (~df["ok"].astype(bool)).any():
    print(df[~df["ok"].astype(bool)][["job_id", "error"]].to_string(index=False))
