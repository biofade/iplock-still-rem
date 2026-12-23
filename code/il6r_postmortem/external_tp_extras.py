# -*- coding: utf-8 -*-
"""Atom-level white-box extras for the UNSEEN_TARGET external true positives.

Used only for the post-mortem comparison of the IL6R high-iPTM zero-hit group
and the Batch1 MiniProtein group against external true binders.  The definition
is identical to score_96_raw.atom_extra_stats.
"""
import os
for _k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_k, "1")
import sys, math
from pathlib import Path
import numpy as np
import pandas as pd
from multiprocessing import Pool
from scipy.spatial import cKDTree

sys.path.insert(0, r"D:\dsh\cache\tmp\il6r_postmortem_deps")
sys.path.insert(0, r"D:\dsh\work\still_v7")
sys.path.insert(0, r"D:\dsh\downloads\STILL_V6\code")
import still_v6_core as v6

BASE = Path(r"D:\dsh\downloads\paper3_supplement_experiments\exp5_il6r_postmortem")
RES = BASE / "results"
F = pd.read_pickle(r"D:\dsh\work\paper_bundle\base_scores.pkl")
R = pd.read_csv(RES / "external_5820_still_rem_scope_p0.csv", low_memory=False)
R_cols = ["uid", "dew_pos", "dew_neg", "dew_denom", "dew_n_polar", "dew_n_pairs"]
R2 = R[R_cols].copy()
F = F.merge(R2, on="uid", how="left")
dev_targets = set(F[F["subset"] == "dev"]["target"].astype(str))
EXT5 = ["ABG", "BENCHBENCH", "EGFR_R2", "PDBENCH", "SCORPION"]
T = F[(F["subset"] == "external") & (F["cohort"].isin(EXT5)) &
      (pd.to_numeric(F["label"], errors="coerce") == 1.0) &
      (~F["target"].astype(str).isin(dev_targets))].copy()
recs = T.to_dict("records")
print("unseen external TP rows", len(recs), flush=True)


def atom_extra_stats(p, rem):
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
    xB = np.vstack([c.coords for c in p.binder]); xT = np.vstack([c.coords for c in p.target])
    chB = np.vstack([c.channels for c in p.binder]); chT = np.vstack([c.channels for c in p.target])
    qB = np.concatenate([c.charges for c in p.binder]); qT = np.concatenate([c.charges for c in p.target])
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
    tilde[:nB_at] = qb[resB]; tilde[nB_at:] = qt[resT]
    tree = cKDTree(x)
    pairs = tree.query_pairs(3.8, output_type="ndarray")
    s = np.zeros(len(x))
    if len(pairs):
        ia, ib = pairs[:, 0], pairs[:, 1]
        dd = np.linalg.norm(x[ia] - x[ib], axis=1)
        m = (dd >= 2.4) & (dd <= 3.8) & polar[ia] & polar[ib] & ((don[ia] & acc[ib]) | (acc[ia] & don[ib]))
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
    # salt bridges
    resnames_atom = []
    for c in p.binder:
        for ri in range(c.n_res):
            resnames_atom.extend([c.resnames[ri]] * int(np.sum(c.residx == ri)))
    for c in p.target:
        for ri in range(c.n_res):
            resnames_atom.extend([c.resnames[ri]] * int(np.sum(c.residx == ri)))
    pos_atom = np.array([(q > 0) and (rn in ("ARG", "LYS")) for q, rn in zip(qa, resnames_atom)])
    neg_atom = np.array([(q < 0) and (rn in ("ASP", "GLU")) for q, rn in zip(qa, resnames_atom)])
    salt_atom_pairs = 0; salt_res_pairs = set()
    if pos_atom.any() and neg_atom.any():
        treeB = cKDTree(xB); treeT = cKDTree(xT)
        sd = treeB.sparse_distance_matrix(treeT, 4.0, output_type="coo_matrix")
        for i, j, r_ij in zip(np.asarray(sd.row, int), np.asarray(sd.col, int), np.asarray(sd.data, float)):
            if r_ij <= 0: continue
            if (pos_atom[i] and neg_atom[nB_at + j]) or (neg_atom[i] and pos_atom[nB_at + j]):
                salt_atom_pairs += 1; salt_res_pairs.add((int(resB[i]), int(resT[j])))
    out["n_interface_salt_bridges_atom_pairs"] = int(salt_atom_pairs)
    out["n_interface_salt_bridges_res_pairs"] = int(len(salt_res_pairs))
    return out


def prep(rec):
    r = dict(rec)
    for k in ["plddt_path", "confidence_path", "binder_seq", "target_seq", "pae_format"]:
        v = r.get(k)
        if v is None or (isinstance(v, float) and math.isnan(v)) or str(v) in ("nan", "None", ""):
            r[k] = None if k != "pae_format" else "npz"
    return r


def work(rec):
    try:
        r = prep(rec)
        p = v6.parse_complex(r, {}, mode="static")
        o = atom_extra_stats(p, r)
        o.update(uid=rec["uid"], job_id=rec.get("job_id"), cohort=rec.get("cohort"),
                 target=rec.get("target"), ok=True, error="")
        return o
    except Exception as e:
        return dict(uid=rec.get("uid"), job_id=rec.get("job_id"), cohort=rec.get("cohort"),
                    target=rec.get("target"), ok=False, error=f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    rows = []
    with Pool(4) as pool:
        for i, o in enumerate(pool.imap_unordered(work, recs, chunksize=2), 1):
            rows.append(o)
            if i % 20 == 0 or i == len(recs):
                print(f"{i}/{len(recs)}", flush=True)
    df = pd.DataFrame(rows)
    # preserve original order
    df = T[["uid"]].merge(df, on="uid", how="left")
    df.to_csv(RES / "external_unseen_tp_extras.csv", index=False)
    print("wrote", RES / "external_unseen_tp_extras.csv", df.shape,
          "errors", int((~df["ok"].astype(bool)).sum()), flush=True)
