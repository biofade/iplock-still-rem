"""Per-complex baseline operators for the baseline-freeze plan.

All scores are oriented so that higher = stronger predicted binding.
Reuses the validated STILL v7 structure/PAE parser (still_v7_core.py).
"""
from __future__ import annotations
import json, math, os, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import still_v7_core as v7

_SPHERE_CACHE = {}


def unit_sphere(n_points: int = 100) -> np.ndarray:
    if n_points not in _SPHERE_CACHE:
        i = np.arange(n_points, dtype=float) + 0.5
        phi = np.arccos(1.0 - 2.0 * i / n_points)
        theta = np.pi * (1.0 + 5.0 ** 0.5) * i
        _SPHERE_CACHE[n_points] = np.stack(
            [np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)
    return _SPHERE_CACHE[n_points]


def sasa_atoms(coords: np.ndarray, radii: np.ndarray, probe: float = 1.4, n_points: int = 64) -> float:
    """Shrake-Rupley SASA of heavy atoms; vectorised over each atom's neighbours."""
    if len(coords) == 0:
        return 0.0
    R = np.asarray(radii, float) + probe
    tree = cKDTree(coords)
    rmax = float(R.max())
    nbs = tree.query_ball_point(coords, R + rmax, return_sorted=False)
    sp = unit_sphere(n_points)
    total = 0.0
    for i in range(len(coords)):
        nb = np.asarray(nbs[i], int)
        if len(nb):
            diff = coords[nb] - coords[i]
            dd = np.sqrt((diff * diff).sum(1))
            nb = nb[(nb != i) & (dd < R[i] + R[nb])]
        if len(nb) == 0:
            total += 4.0 * math.pi * R[i] * R[i]
            continue
        pts = coords[i] + R[i] * sp
        d2 = ((pts[:, None, :] - coords[nb][None, :, :]) ** 2).sum(2)
        buried = (d2 < (R[nb] ** 2)[None, :]).any(1)
        total += 4.0 * math.pi * R[i] * R[i] * (1.0 - float(buried.mean()))
    return float(total)


def dsasa_interface(xB, radB, xT, radT, probe: float = 1.4, n_points: int = 64) -> float:
    """Exact buried surface area using only cross-interface atoms.

    For any atom that has no atom of the partner chain within
    R_i + max(R_j), its SASA contribution is identical in the isolated chain
    and in the complex; therefore only the shell atoms need SASA evaluations.
    This is algebraically identical to 0.5*(SASA(B)+SASA(T)-SASA(B+T)).
    """
    xB = np.asarray(xB, float); xT = np.asarray(xT, float)
    R_B = np.asarray(radB, float) + probe; R_T = np.asarray(radT, float) + probe
    treeB = cKDTree(xB); treeT = cKDTree(xT)
    maxT = float(R_T.max()); maxB = float(R_B.max())
    selB = treeT.query_ball_point(xB, R_B + maxT, return_length=True) > 0
    selT = treeB.query_ball_point(xT, R_T + maxB, return_length=True) > 0
    xC = np.vstack([xB, xT]); R_C = np.concatenate([R_B, R_T]); treeC = cKDTree(xC); maxC = float(R_C.max())
    sp = unit_sphere(n_points)
    nB = len(xB)

    def frac_buried(center, Ri, nb_coords, nb_R):
        if len(nb_coords) == 0:
            return 0.0
        pts = center + Ri * sp
        d2 = ((pts[:, None, :] - nb_coords[None, :, :]) ** 2).sum(2)
        return float((d2 < (nb_R ** 2)[None, :]).any(1).mean())

    total = 0.0
    for i in np.where(selB)[0]:
        Ri = R_B[i]; center = xC[i]
        nb = np.asarray(treeC.query_ball_point(center, Ri + maxC, return_sorted=False), int)
        if len(nb):
            diff = xC[nb] - center; dd = np.sqrt((diff * diff).sum(1))
            nb = nb[(nb != i) & (dd < Ri + R_C[nb])]
        nbc = nb
        nba = nb[(nb < nB) & (nb != i)]
        bc = frac_buried(center, Ri, xC[nbc], R_C[nbc])
        ba = frac_buried(center, Ri, xC[nba], R_C[nba])
        total += 4.0 * math.pi * Ri * Ri * (bc - ba)
    for j0 in np.where(selT)[0]:
        j = j0 + nB; Rj = R_T[j0]; center = xC[j]
        nb = np.asarray(treeC.query_ball_point(center, Rj + maxC, return_sorted=False), int)
        if len(nb):
            diff = xC[nb] - center; dd = np.sqrt((diff * diff).sum(1))
            nb = nb[(nb != j) & (dd < Rj + R_C[nb])]
        nbc = nb
        nba = nb[(nb >= nB) & (nb != j)]
        bc = frac_buried(center, Rj, xC[nbc], R_C[nbc])
        ba = frac_buried(center, Rj, xC[nba], R_C[nba])
        total += 4.0 * math.pi * Rj * Rj * (bc - ba)
    return float(0.5 * total)


def read_confidence(path):
    out = dict(ipTM=np.nan, ptm=np.nan, confidence_score=np.nan, ranking_confidence=np.nan)
    if not path:
        return out
    p = Path(str(path))
    if not p.exists():
        return out
    try:
        j = json.loads(p.read_text(encoding='utf-8', errors='replace'))
    except Exception:
        return out
    if isinstance(j, list):
        j = j[0] if j and isinstance(j[0], dict) else {}
    if not isinstance(j, dict):
        return out
    iptm = j.get('iptm')
    if iptm is None or (isinstance(iptm, float) and not math.isfinite(iptm)):
        iptm = j.get('protein_iptm')
    ptm = j.get('ptm')
    cs = j.get('confidence_score')
    try:
        iptm = float(iptm) if iptm is not None else np.nan
    except Exception:
        iptm = np.nan
    try:
        ptm = float(ptm) if ptm is not None else np.nan
    except Exception:
        ptm = np.nan
    try:
        cs = float(cs) if cs is not None else np.nan
    except Exception:
        cs = np.nan
    # v2 correction: ranking_confidence is the standard 0.8*ipTM+0.2*pTM
    # composite, NOT Boltz's native confidence_score (which empirically equals
    # 0.8*complex_pLDDT + 0.2*ipTM).  confidence_score is kept as its own column.
    rc = 0.8 * iptm + 0.2 * ptm if np.isfinite(iptm) and np.isfinite(ptm) else np.nan
    out.update(ipTM=iptm, ptm=ptm, confidence_score=cs if np.isfinite(cs) else np.nan,
               ranking_confidence=rc)
    return out


def _dedup_pairs(ib, it, r):
    if len(r):
        order = np.lexsort((it, ib, r))
        ib, it, r = ib[order], it[order], r[order]
        keep = np.ones(len(r), bool)
        keep[1:] = ~((ib[1:] == ib[:-1]) & (it[1:] == it[:-1]) & (np.abs(r[1:] - r[:-1]) < 1e-7))
        ib, it, r = ib[keep], it[keep], r[keep]
    return ib, it, r


def compute_baselines(p, conf_path=None, compute_sasa=True):
    """p: ParsedComplex from still_v7_core.parse_complex; returns dict of baselines."""
    out = {}
    nB, nT = p.nB, p.nT
    pae = np.asarray(p.pae, np.float32)
    sym = 0.5 * (pae[:nB, nB:] + pae[nB:, :nB].T).astype(np.float64)
    pld_b = p.plddt[:nB].astype(np.float64) * 100.0
    pld_t = p.plddt[nB:].astype(np.float64) * 100.0

    cbB = np.vstack([c.cb for c in p.binder]); cbT = np.vstack([c.cb for c in p.target])
    dcb = np.linalg.norm(cbB[:, None, :] - cbT[None, :, :], axis=2)
    m8 = dcb < 8.0
    m10 = dcb < 10.0

    # --- PAE / ipSAE baselines ---
    di = v7.direction_info(p.pae, nB, nT)
    out['ipSAE_min'] = float(di['S_k'])
    out['ipSAE_max'] = float(max(di['S_bt'], di['S_tb']))
    out['neg_min_pAE'] = float(-(sym.min() if sym.size else np.nan))
    if m10.any():
        out['neg_pAE_interaction'] = float(-sym[m10].mean())
    else:
        out['neg_pAE_interaction'] = float(-sym.mean()) if sym.size else np.nan

    # --- pLDDT baselines (C-beta interface, < 8 A) ---
    out['binder_pLDDT'] = float(np.mean(pld_b)) if len(pld_b) else np.nan
    b_if = np.where(m8.any(axis=1))[0]
    t_if = np.where(m8.any(axis=0))[0]
    if len(b_if) + len(t_if):
        out['interface_pLDDT'] = float(np.mean(np.concatenate([pld_b[b_if], pld_t[t_if]])))
    else:
        out['interface_pLDDT'] = np.nan
    n_if_cb = int(m8.sum())
    mean_if_cb = out['interface_pLDDT'] if np.isfinite(out['interface_pLDDT']) else 0.0
    x_pdq = mean_if_cb * math.log10(n_if_cb + 1.0)
    out['pDockQ'] = float(0.724 / (1.0 + math.exp(-0.052 * (x_pdq - 152.611))) + 0.018)
    out['n_if_cb8'] = n_if_cb

    # --- heavy-atom cross-chain pair block (<= 8 A) ---
    bres = np.concatenate([c.residx + off for off, c in zip(
        np.cumsum([0] + [c.n_res for c in p.binder[:-1]]), p.binder)])
    tres = np.concatenate([c.residx + off for off, c in zip(
        np.cumsum([0] + [c.n_res for c in p.target[:-1]]), p.target)])
    xB = np.vstack([c.coords for c in p.binder]); xT = np.vstack([c.coords for c in p.target])
    radB = np.concatenate([c.radii for c in p.binder]); radT = np.concatenate([c.radii for c in p.target])
    chB = np.vstack([c.channels for c in p.binder]); chT = np.vstack([c.channels for c in p.target])
    treeB = cKDTree(xB); treeT = cKDTree(xT)
    ib, it, r = v7._pair_block(treeB, treeT, 8.0)
    ib, it, r = _dedup_pairs(ib, it, r)

    # heavy-atom interface residue pairs
    if len(ib):
        rb = bres[ib].astype(np.int64); rt = tres[it].astype(np.int64)
        code = rb * np.int64(nT) + rt
        ucode = np.unique(code)
        b_u = ucode // np.int64(nT); t_u = ucode % np.int64(nT)
        out['interface_contacts_8A'] = int(len(ucode))
        hb_if = np.unique(np.concatenate([b_u, t_u]))
        plddt_hi = np.concatenate([pld_b[b_u], pld_t[t_u]])
        out['mean_if_plddt_heavy8'] = float(plddt_hi.mean()) if len(plddt_hi) else np.nan
        pbar = float(np.mean(1.0 / (1.0 + (sym[b_u, t_u] / 10.0) ** 2)))
        out['pDockQ2'] = float(1.31 / (1.0 + math.exp(-0.084 * (out['mean_if_plddt_heavy8'] * pbar - 84.733))) + 0.005)
        out['pDockQ2_pbar'] = pbar
    else:
        out['interface_contacts_8A'] = 0
        out['mean_if_plddt_heavy8'] = np.nan
        out['pDockQ2'] = float(1.31 / (1.0 + math.exp(0.084 * 84.733)) + 0.005)
        out['pDockQ2_pbar'] = 0.0

    # H-bonds: cross-chain DON-ACC heavy-atom pairs [2.4, 3.5] A
    donB = chB[:, v7.CH_DON] > 0.5; accB = chB[:, v7.CH_ACC] > 0.5
    donT = chT[:, v7.CH_DON] > 0.5; accT = chT[:, v7.CH_ACC] > 0.5
    if len(r):
        hb = (r >= 2.4) & (r <= 3.5) & ((donB[ib] & accT[it]) | (accB[ib] & donT[it]))
        out['interface_hbonds'] = int(hb.sum())
        clash = r < 0.60 * (radB[ib] + radT[it])
        out['neg_clash_count'] = float(-int(clash.sum()))
    else:
        out['interface_hbonds'] = 0
        out['neg_clash_count'] = 0.0

    # --- dSASA (heavy atoms) ---
    if compute_sasa:
        out['dSASA'] = dsasa_interface(xB, radB, xT, radT, probe=1.4, n_points=64)
        out['sasa_binder'] = np.nan; out['sasa_target'] = np.nan; out['sasa_complex'] = np.nan
    else:
        out['sasa_binder'] = np.nan; out['sasa_target'] = np.nan; out['sasa_complex'] = np.nan
        out['dSASA'] = np.nan

    # --- native confidence baselines ---
    out.update(read_confidence(conf_path))
    out['raw_iptm'] = out['ipTM']
    out['nB'] = int(nB); out['nT'] = int(nT)
    return out
