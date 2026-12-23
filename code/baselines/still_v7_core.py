"""STILL v6.0 core: fully vectorized, CPU-only scoring from CIF + PAE + pLDDT.

This module deliberately contains no reads of legacy U6/v3/v4/v5 feature or
score tables.  Structure parsing uses gemmi; all atom-pair interaction terms
use scipy.spatial.cKDTree + NumPy.  Target GNM uses scipy.sparse.linalg.eigsh.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from Bio import Align
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

try:
    import gemmi
except Exception as exc:  # pragma: no cover
    gemmi = None
    _GEMMI_ERR = exc


# ---------------------------------------------------------------------------
# chemical definitions (self-contained; prompt section 2)
# ---------------------------------------------------------------------------
AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M",
}

AROM_C = {
    "PHE": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TYR": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TRP": {"CG", "CD1", "CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
    "HIS": {"CG", "CD2", "CE1"},
}
CARBONYL_C = {
    "ASP": {"CG"}, "ASN": {"CG"}, "GLU": {"CD"}, "GLN": {"CD"},
    "ARG": {"CZ"},
}
DONORS = {
    "ASN": {"ND2"}, "GLN": {"NE2"}, "HIS": {"ND1", "NE2"},
    "LYS": {"NZ"}, "ARG": {"NE", "NH1", "NH2"}, "SER": {"OG"},
    "THR": {"OG1"}, "TYR": {"OH"}, "TRP": {"NE1"},
}
ACCEPTORS = {
    "ASN": {"OD1"}, "GLN": {"OE1"}, "ASP": {"OD1", "OD2"},
    "GLU": {"OE1", "OE2"}, "HIS": {"ND1", "NE2"}, "SER": {"OG"},
    "THR": {"OG1"}, "TYR": {"OH"},
}
POS_CHARGE = {
    "ARG": {"NH1": 0.5, "NH2": 0.5},
    "LYS": {"NZ": 1.0},
    "HIS": {"ND1": 0.15, "NE2": 0.15},
}
NEG_CHARGE = {
    "ASP": {"OD1": -0.5, "OD2": -0.5},
    "GLU": {"OE1": -0.5, "OE2": -0.5},
}
MAINCHAIN_ATOMS = {"N", "CA", "C", "O", "OXT"}
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "H": 1.20,
       "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98, "SE": 1.90}

# 6 channels: HYDRO, AROM, DON, ACC, POS, NEG
CH_HYDRO, CH_AROM, CH_DON, CH_ACC, CH_POS, CH_NEG = range(6)

# P1 pair table over the six channels.  Values: (weight, sigma).
W_TRAP_VAR: Dict[Tuple[int, int], Tuple[float, float]] = {
    (CH_HYDRO, CH_HYDRO): (1.0, 5.5),
    (CH_AROM, CH_AROM): (1.0, 5.5),
    (CH_HYDRO, CH_AROM): (1.0, 5.5),
    (CH_AROM, CH_HYDRO): (1.0, 5.5),
    (CH_AROM, CH_POS): (1.2, 5.5),
    (CH_POS, CH_AROM): (1.2, 5.5),
    (CH_DON, CH_ACC): (1.5, 4.0),
    (CH_ACC, CH_DON): (1.5, 4.0),
    (CH_POS, CH_NEG): (1.8, 6.0),
    (CH_NEG, CH_POS): (1.8, 6.0),
    (CH_POS, CH_POS): (-1.2, 6.0),
    (CH_NEG, CH_NEG): (-1.2, 6.0),
    (CH_HYDRO, CH_POS): (-0.6, 4.5),
    (CH_POS, CH_HYDRO): (-0.6, 4.5),
    (CH_HYDRO, CH_NEG): (-0.6, 4.5),
    (CH_NEG, CH_HYDRO): (-0.6, 4.5),
}

# P2 local chemistry match table over the six channels.
M_CHEM: Dict[Tuple[int, int], float] = {
    (CH_HYDRO, CH_HYDRO): 1.0,
    (CH_AROM, CH_AROM): 1.0,
    (CH_AROM, CH_POS): 1.0,
    (CH_POS, CH_AROM): 1.0,
    (CH_DON, CH_ACC): 1.0,
    (CH_ACC, CH_DON): 1.0,
    (CH_POS, CH_NEG): 1.0,
    (CH_NEG, CH_POS): 1.0,
    (CH_POS, CH_POS): -1.5,
    (CH_NEG, CH_NEG): -1.5,
    (CH_HYDRO, CH_POS): -0.8,
    (CH_POS, CH_HYDRO): -0.8,
    (CH_HYDRO, CH_NEG): -0.8,
    (CH_NEG, CH_HYDRO): -0.8,
}


def _atom_chem(resname: str, atom_name: str, element: str):
    """Return 6-channel float32 vector, mainchain mask, donor/acceptor side flags, q."""
    r = resname.upper()
    a = atom_name.upper()
    el = element.upper()
    ch = np.zeros(6, dtype=np.float32)
    if el == "C":
        if a in AROM_C.get(r, set()):
            ch[CH_AROM] = 1.0
        elif a == "C" or a in CARBONYL_C.get(r, set()):
            pass
        else:
            ch[CH_HYDRO] = 1.0
    elif el == "S" and ((r == "MET" and a == "SD") or (r == "CYS" and a == "SG")):
        ch[CH_HYDRO] = 1.0
    is_main = a in MAINCHAIN_ATOMS
    if (a == "N" and r != "PRO") or a in DONORS.get(r, set()):
        ch[CH_DON] = 1.0
    if a in ("O", "OXT") or a in ACCEPTORS.get(r, set()):
        ch[CH_ACC] = 1.0
    q = 0.0
    if a in POS_CHARGE.get(r, {}):
        ch[CH_POS] = 1.0
        q += POS_CHARGE[r][a]
    if a in NEG_CHARGE.get(r, {}):
        ch[CH_NEG] = 1.0
        q += NEG_CHARGE[r][a]
    return ch, is_main, q


def _align_mapping(query: str, target: str) -> Tuple[np.ndarray, float]:
    """Map every query residue to a target index (or -1); return mapping, coverage."""
    if query == target:
        return np.arange(len(query), dtype=np.int32), 1.0
    al = Align.PairwiseAligner()
    al.mode = "global"
    al.match_score = 2
    al.mismatch_score = -1
    al.open_gap_score = -5
    al.extend_gap_score = -0.5
    try:
        aln = al.align(query, target)[0]
    except Exception:
        return np.full(len(query), -1, dtype=np.int32), 0.0
    s1, s2 = aln[0], aln[1]
    mp = np.full(len(query), -1, dtype=np.int32)
    i = j = 0
    for x, y in zip(s1, s2):
        if x != "-" and y != "-":
            mp[i] = j
            i += 1
            j += 1
        elif x != "-":
            i += 1
        elif y != "-":
            j += 1
    cov = float((mp >= 0).sum()) / max(len(query), 1)
    return mp, cov


def _seq_identity(query: str, target: str) -> Tuple[float, float]:
    mp, cov = _align_mapping(query, target)
    if len(query) == 0:
        return 0.0, 0.0
    ident = float(sum(1 for i, j in enumerate(mp) if j >= 0 and query[i] == target[j]))
    return ident / max(len(query), 1), cov


@dataclass
class ChainData:
    id: str
    seq: str
    resnames: List[str]
    resseq: np.ndarray
    ca: np.ndarray
    cb: np.ndarray
    ca_bfac: np.ndarray
    coords: np.ndarray
    names: List[str]
    elements: List[str]
    residx: np.ndarray
    channels: np.ndarray
    mainchain: np.ndarray
    charges: np.ndarray
    radii: np.ndarray
    ca_idx: np.ndarray
    cb_idx: np.ndarray
    n_res: int

    def copy(self) -> "ChainData":
        return ChainData(
            id=self.id, seq=self.seq, resnames=list(self.resnames),
            resseq=self.resseq.copy(), ca=self.ca.copy(), cb=self.cb.copy(),
            ca_bfac=self.ca_bfac.copy(), coords=self.coords.copy(),
            names=list(self.names), elements=list(self.elements),
            residx=self.residx.copy(), channels=self.channels.copy(),
            mainchain=self.mainchain.copy(), charges=self.charges.copy(),
            radii=self.radii.copy(), ca_idx=self.ca_idx.copy(),
            cb_idx=self.cb_idx.copy(), n_res=self.n_res,
        )

    def jitter(self, sigma: float, rng: np.random.Generator) -> "ChainData":
        c = self.copy()
        if sigma <= 0 or len(c.coords) == 0:
            return c
        c.coords = c.coords + rng.normal(0.0, sigma, size=c.coords.shape)
        c.ca = c.coords[c.ca_idx].copy()
        c.cb = c.coords[c.cb_idx].copy()
        return c


def read_protein_chains(cif_path: str) -> List[ChainData]:
    if gemmi is None:  # pragma: no cover
        raise ImportError(f"gemmi is required: {_GEMMI_ERR}")
    st = gemmi.read_structure(str(cif_path))
    if len(st) == 0:
        return []
    model = st[0]
    out: List[ChainData] = []
    for ch in model:
        residues = []
        for r in ch:
            rn = r.name.upper()
            if rn not in AA3:
                continue
            a = r.find_atom("CA", "*")
            if a is None or a.element.name.upper() != "C":
                continue
            residues.append(r)
        if not residues:
            continue
        seq, resnames, resseq = [], [], []
        ca, cb, bfac = [], [], []
        coords, names, elems, residx, chans, mains, charges, radii = [], [], [], [], [], [], [], []
        ca_idx, cb_idx = [], []
        for ri, r in enumerate(residues):
            rn = r.name.upper()
            resnames.append(rn)
            seq.append(AA3.get(rn, "X"))
            resseq.append(int(r.seqid.num))
            a_ca = r.find_atom("CA", "*")
            v_ca = np.array([a_ca.pos.x, a_ca.pos.y, a_ca.pos.z], float)
            a_cb = r.find_atom("CB", "*")
            v_cb = np.array([a_cb.pos.x, a_cb.pos.y, a_cb.pos.z], float) if a_cb is not None else v_ca.copy()
            ca.append(v_ca); cb.append(v_cb); bfac.append(float(a_ca.b_iso))
            first = True
            for at in r:
                el = at.element.name.upper()
                if el == "H":
                    continue
                nm = at.name.upper()
                coords.append([at.pos.x, at.pos.y, at.pos.z])
                names.append(nm); elems.append(el)
                residx.append(ri)
                chv, ismain, q = _atom_chem(rn, nm, el)
                chans.append(chv); mains.append(ismain); charges.append(q)
                radii.append(VDW.get(el, 1.70))
                if nm == "CA" and first:
                    ca_idx.append(len(coords) - 1)
                    first = False
                if nm == "CB":
                    cb_idx.append(len(coords) - 1)
            if len(ca_idx) < ri + 1:
                ca_idx.append(len(coords) - 1)
            if len(cb_idx) < ri + 1:
                cb_idx.append(ca_idx[-1])
        out.append(ChainData(
            id=str(ch.name), seq="".join(seq), resnames=resnames,
            resseq=np.asarray(resseq, int), ca=np.asarray(ca, float),
            cb=np.asarray(cb, float), ca_bfac=np.asarray(bfac, float),
            coords=np.asarray(coords, float), names=names, elements=elems,
            residx=np.asarray(residx, int),
            channels=np.asarray(chans, np.float32),
            mainchain=np.asarray(mains, bool),
            charges=np.asarray(charges, float),
            radii=np.asarray(radii, float),
            ca_idx=np.asarray(ca_idx, int), cb_idx=np.asarray(cb_idx, int),
            n_res=len(residues),
        ))
    return out


def _best_chain_indices(chains: List[ChainData], binder_seq: str) -> List[int]:
    parts = binder_seq.split("|") if "|" in binder_seq else [binder_seq]
    picked: List[int] = []
    used = set()
    for part in parts:
        best = None
        for i, c in enumerate(chains):
            if i in used:
                continue
            if c.seq == part:
                score = (1.0, 1.0, 0.0)
            else:
                ident, cov = _seq_identity(part, c.seq)
                score = (ident, cov, -abs(len(part) - len(c.seq)))
            if best is None or score > best[0]:
                best = (score, i)
        if best is None:
            raise ValueError("no protein chain for binder sequence")
        picked.append(best[1]); used.add(best[1])
    return picked


def _target_order(targets: List[ChainData], binder: List[ChainData]) -> List[ChainData]:
    bcoords = np.vstack([c.coords for c in binder]) if binder else np.zeros((0, 3))
    if len(bcoords) == 0:
        return sorted(targets, key=lambda c: c.id)
    def mind(c: ChainData) -> float:
        if len(c.coords) == 0:
            return float("inf")
        return float(np.linalg.norm(c.coords[:, None, :] - bcoords[None, :, :], axis=2).min())
    return sorted(targets, key=lambda c: (mind(c), c.id))


def _load_pae(rec: Dict[str, Any]):
    path = str(rec["pae"])
    fmt = str(rec.get("pae_format", "")).lower()
    tokens = None
    if path.endswith(".json") or fmt == "json":
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        if isinstance(d, list):
            d = d[0]
        pae = np.asarray(d["predicted_aligned_error"], dtype=np.float32)
    else:
        z = np.load(path, allow_pickle=True)
        pae = np.asarray(z["pae"], dtype=np.float32)
        if "token_chain_ids" in z.files and "token_res_ids" in z.files:
            ent = None
            if "token_entity" in z.files:
                ent = np.asarray(z["token_entity"]).astype(str)
            tokens = dict(
                chain=np.asarray(z["token_chain_ids"]).astype(str),
                res=np.asarray(z["token_res_ids"]).astype(int),
                entity=ent,
            )
        z.close()
    return pae, tokens


def _token_map_for_chains(chains: List[ChainData], tokens: Dict[str, Any]) -> Optional[Dict[str, np.ndarray]]:
    prot = np.ones(len(tokens["chain"]), bool)
    if tokens.get("entity") is not None:
        prot = tokens["entity"] == "protein"
    tmap = {}
    for i, (cid, rid) in enumerate(zip(tokens["chain"], tokens["res"])):
        if not prot[i]:
            continue
        key = (str(cid), int(rid))
        if key not in tmap:
            tmap[key] = i
    out = {}
    for c in chains:
        idx = []
        for rid in c.resseq:
            k = tmap.get((c.id, int(rid)))
            if k is None:
                return None
            idx.append(k)
        out[c.id] = np.asarray(idx, int)
    return out


def _manifest_token_map(chains: List[ChainData], binder_ids: List[int],
                        target_ids_cif: List[int], binder_seq: str,
                        target_seq: str) -> Optional[Dict[str, np.ndarray]]:
    """Map CIF residues into PAE order when PAE has manifest-sequence length."""
    if len(binder_ids) != 1 or len(target_ids_cif) != 1:
        return None
    b = chains[binder_ids[0]]
    t = chains[target_ids_cif[0]]
    bmp, bcov = _align_mapping(b.seq, binder_seq)
    tmp, tcov = _align_mapping(t.seq, target_seq)
    if (bmp < 0).any() or (tmp < 0).any():
        return None
    # Af2-style output follows the CIF's chain order; each chain occupies a
    # block whose length is the manifest sequence length.
    blocks = []
    pos = 0
    for c in chains:
        if c.id == b.id:
            ln = len(binder_seq)
        elif c.id == t.id:
            ln = len(target_seq)
        else:
            return None
        blocks.append((c.id, pos, ln))
        pos += ln
    if pos != len(binder_seq) + len(target_seq):
        return None
    out = {}
    for cid, off, ln in blocks:
        if cid == b.id:
            out[cid] = off + bmp
        else:
            out[cid] = off + tmp
    return out


def _bool_plddt(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    if v.size == 0:
        return v
    if float(np.nanmax(v)) <= 1.05:
        return np.clip(np.nan_to_num(v, nan=0.0), 0.0, 1.0)
    return np.clip(np.nan_to_num(v, nan=0.0) / 100.0, 0.0, 1.0)


@dataclass
class ParsedComplex:
    rec: Dict[str, Any]
    chains: List[ChainData]          # binder then target (canonical order)
    binder: List[ChainData]
    target: List[ChainData]
    pae: np.ndarray                  # binder+target, float32
    nB: int
    nT: int
    plddt: np.ndarray                # all residues in binder+target order
    target_mu: np.ndarray            # per target residue
    mapping_ok: bool
    target_map_coverage: float
    pae_mode: str
    pae_changed: bool = False


def parse_complex(rec: Dict[str, Any], esm_cache: Dict[str, np.ndarray],
                  mode: str = "static", jitter_sigma: float = 0.5,
                  pae_jitter_sigma: float = 0.5, coverage_report: Optional[dict] = None) -> ParsedComplex:
    chains = read_protein_chains(str(rec["cif"]))
    if len(chains) < 2:
        raise ValueError(f"{rec['design_id']}: fewer than two protein chains")
    binder_ids = _best_chain_indices(chains, str(rec["binder_seq"]))
    binder_set = set(binder_ids)
    target_ids_cif = [i for i in range(len(chains)) if i not in binder_set]
    if not target_ids_cif:
        raise ValueError(f"{rec['design_id']}: no target chain")
    binder = [chains[i] for i in binder_ids]
    targets_cif = [chains[i] for i in target_ids_cif]
    targets = _target_order(targets_cif, binder)

    pae_raw, tokens = _load_pae(rec)
    pae_n = int(pae_raw.shape[0])
    map_mode = ""
    cmap = None
    if tokens is not None:
        cmap = _token_map_for_chains(chains, tokens)
        if cmap is not None:
            map_mode = "tokens"
    total_cif = sum(c.n_res for c in chains)
    if cmap is None and pae_n == total_cif:
        out = {}
        pos = 0
        for c in chains:
            out[c.id] = np.arange(pos, pos + c.n_res, dtype=int)
            pos += c.n_res
        cmap = out
        map_mode = "cif_order"
    if cmap is None:
        cmap = _manifest_token_map(chains, binder_ids, target_ids_cif,
                                   str(rec["binder_seq"]), str(rec["target_seq"]))
        if cmap is not None:
            map_mode = "manifest_alignment"
    if cmap is None:
        raise ValueError(f"{rec['design_id']}: cannot map PAE tokens ({pae_n})")

    ordered = binder + targets
    order_idx = np.concatenate([cmap[c.id] for c in ordered])
    if order_idx.max() >= pae_n or len(order_idx) == 0:
        raise ValueError(f"{rec['design_id']}: token index out of range")
    pae = pae_raw[np.ix_(order_idx, order_idx)].astype(np.float32, copy=True)

    # pLDDT.  Residue-level CIF B-factors follow the parsed CIF residues, not
    # necessarily the PAE token table (PAE may contain unresolved residues or
    # extra ligand/nucleic tokens).  External token-level pLDDT is mapped with
    # the same per-chain token map.
    plddt_path = rec.get("plddt_path")
    has_external_plddt = plddt_path is not None and str(plddt_path).strip().lower() not in ("", "nan", "none")
    if has_external_plddt:
        z = np.load(str(plddt_path), allow_pickle=True)
        pv = np.ravel(np.asarray(z["plddt"], dtype=np.float32))
        parts = []
        if len(pv) == pae_n:
            for c in ordered:
                parts.append(pv[cmap[c.id]])
        elif len(pv) == total_cif:
            res_vals = np.empty(total_cif, np.float32)
            off = 0
            for c in chains:
                res_vals[off:off + c.n_res] = pv[off:off + c.n_res]
                off += c.n_res
            # map CIF residue positions to the ordered chain order
            cif_pos = {}
            off = 0
            for c in chains:
                cif_pos[c.id] = np.arange(off, off + c.n_res)
                off += c.n_res
            for c in ordered:
                parts.append(res_vals[cif_pos[c.id]])
        else:
            # Atom-level fallback: average heavy atoms per residue.
            atom_offsets = np.concatenate([[0], np.cumsum([len(c.coords) for c in chains])])
            res_vals = np.empty(total_cif, np.float32)
            for ci, c in enumerate(chains):
                for ri in range(c.n_res):
                    m = c.residx == ri
                    idxs = np.where(m)[0] + atom_offsets[ci]
                    if len(idxs) and idxs.max() < len(pv):
                        res_vals[sum(cc.n_res for cc in chains[:ci]) + ri] = float(np.mean(pv[idxs]))
                    else:
                        res_vals[sum(cc.n_res for cc in chains[:ci]) + ri] = float(c.ca_bfac[ri])
            cif_pos = {}
            off = 0
            for c in chains:
                cif_pos[c.id] = np.arange(off, off + c.n_res)
                off += c.n_res
            for c in ordered:
                parts.append(res_vals[cif_pos[c.id]])
        pld_all = np.concatenate(parts)
    else:
        pld_all = np.concatenate([c.ca_bfac for c in ordered], axis=0)
    pld_all = _bool_plddt(pld_all)

    # deterministic 4A perturbation: PAE first, then atom coordinates
    seed = int(hashlib.sha256((str(rec["design_id"]) + "|rep1").encode()).hexdigest()[:8], 16)
    pae_changed = False
    if mode == "4a":
        if pae_jitter_sigma > 0:
            pae_before = pae.copy()
            rng = np.random.default_rng(seed + 7919)
            pae = np.clip(pae + rng.normal(0.0, pae_jitter_sigma, size=pae.shape).astype(np.float32), 0.0, None)
            pae_changed = not bool(np.array_equal(pae_before, pae))
        if jitter_sigma > 0:
            rng = np.random.default_rng(seed + 104729)
            binder = [c.jitter(jitter_sigma, rng) for c in binder]
            targets = [c.jitter(jitter_sigma, rng) for c in targets]
            ordered = binder + targets

    nB = sum(c.n_res for c in binder)
    nT = sum(c.n_res for c in targets)
    # ESM mapping (chain-resolved, sequence-aligned)
    mu_parts = []
    covs = []
    map_ok = True
    for c in targets:
        ref_seq = rec.get("esm_ref_seq")
        if ref_seq is None or (isinstance(ref_seq, float) and math.isnan(ref_seq)) or str(ref_seq).strip() in ("", "nan", "None"):
            ref_seq = c.seq
        ref_seq = str(ref_seq)
        esm_mu = esm_cache.get(ref_seq)
        if esm_mu is None:
            esm_mu = esm_cache.get(hashlib.sha256(ref_seq.encode()).hexdigest())
        if esm_mu is None:
            esm_mu = esm_cache.get(c.seq)
        if esm_mu is None:
            esm_mu = esm_cache.get(hashlib.sha256(c.seq.encode()).hexdigest())
        if esm_mu is None:
            esm_mu = np.full(len(c.seq), np.nan, dtype=np.float32)
            map_ok = False
            covs.append(0.0)
        else:
            esm_mu = np.asarray(esm_mu, dtype=np.float32)
            if len(esm_mu) == len(ref_seq):
                mp, cov = _align_mapping(c.seq, ref_seq)
                vals = np.full(len(c.seq), np.nan, np.float32)
                good = mp >= 0
                vals[good] = esm_mu[mp[good]]
                mu_parts.append(vals)
                covs.append(cov)
                if not good.all():
                    map_ok = False
            else:
                mu_parts.append(np.full(len(c.seq), np.nan, np.float32))
                covs.append(0.0); map_ok = False
    target_mu = np.concatenate(mu_parts) if mu_parts else np.zeros(0, np.float32)
    cov_mean = float(np.mean(covs)) if covs else 0.0
    if coverage_report is not None:
        coverage_report["n_target_chains"] = len(targets)
        coverage_report["coverage"] = cov_mean
        coverage_report["map_ok"] = bool(map_ok)

    return ParsedComplex(
        rec=rec, chains=ordered, binder=binder, target=targets, pae=pae,
        nB=nB, nT=nT, plddt=pld_all, target_mu=target_mu,
        mapping_ok=bool(map_ok), target_map_coverage=cov_mean,
        pae_mode=map_mode, pae_changed=bool(pae_changed),
    )


# ---------------------------------------------------------------------------
# ipSAE / S_k
# ---------------------------------------------------------------------------
def calc_d0(n: np.ndarray) -> np.ndarray:
    n = np.asarray(n, dtype=float)
    return np.maximum(1.0, 1.24 * (np.maximum(n, 16.0) - 15.0) ** (1.0 / 3.0) - 1.8)


def ipsae_direction(pae_dir: np.ndarray, cut: float = 10.0) -> float:
    valid = pae_dir < cut
    n = valid.sum(axis=1)
    d0 = calc_d0(n)
    ptm = 1.0 / (1.0 + (pae_dir / d0[:, None]) ** 2)
    rows = np.where(valid, ptm, 0.0).sum(axis=1) / np.maximum(n, 1)
    return float(rows.max()) if len(rows) else 0.0


def compute_s_k(pae: np.ndarray, nB: int, nT: int) -> float:
    bt = pae[:nB, nB:]
    tb = pae[nB:, :nB]          # rows are target residues, columns binder residues
    return float(min(ipsae_direction(bt, 10.0), ipsae_direction(tb, 10.0)))


# ---------------------------------------------------------------------------
# per-complex STILL features
# ---------------------------------------------------------------------------
def _pair_block(tree_b: cKDTree, tree_t: cKDTree, rmax: float):
    sdm = tree_b.sparse_distance_matrix(tree_t, rmax, output_type="coo_matrix")
    return (np.asarray(sdm.row, int), np.asarray(sdm.col, int),
            np.asarray(sdm.data, float))


def compute_gap(p: ParsedComplex) -> Dict[str, Any]:
    rec = p.rec
    nB, nT = p.nB, p.nT
    pae = p.pae
    pae_bt = pae[:nB, nB:].astype(np.float32)
    sym = 0.5 * (pae_bt + pae[nB:, :nB].T.astype(np.float32))
    pld_b = p.plddt[:nB]
    p_var = (1.0 / (1.0 + (sym / 8.0) ** 2) * pld_b[:, None]).astype(np.float32)

    cbB = np.vstack([c.cb for c in p.binder])
    cbT = np.vstack([c.cb for c in p.target])
    d_cb = np.linalg.norm(cbB[:, None, :] - cbT[None, :, :], axis=2)
    c_meso = (1.0 / (1.0 + np.exp((d_cb - 8.0) / 1.0))).astype(np.float32)
    q_var = (c_meso * p_var).astype(np.float32)
    sum_c = float(c_meso.sum(dtype=np.float64))
    pbind = 1.0 - np.exp(np.log1p(-np.clip(q_var, 0.0, 1.0 - 1e-12)).sum(axis=0))
    pbind = np.clip(pbind, 0.0, 1.0)
    S_k = compute_s_k(pae, nB, nT)

    # atom views
    bres = np.concatenate([c.residx + off for off, c in zip(
        np.cumsum([0] + [c.n_res for c in p.binder[:-1]]), p.binder)])
    tres = np.concatenate([c.residx + off for off, c in zip(
        np.cumsum([0] + [c.n_res for c in p.target[:-1]]), p.target)])
    xB = np.vstack([c.coords for c in p.binder])
    xT = np.vstack([c.coords for c in p.target])
    elB = np.concatenate([np.asarray(c.elements) for c in p.binder])
    elT = np.concatenate([np.asarray(c.elements) for c in p.target])
    radB = np.concatenate([c.radii for c in p.binder])
    radT = np.concatenate([c.radii for c in p.target])
    chB = np.vstack([c.channels for c in p.binder])
    chT = np.vstack([c.channels for c in p.target])
    mainB = np.concatenate([c.mainchain for c in p.binder])
    mainT = np.concatenate([c.mainchain for c in p.target])
    qB = np.concatenate([c.charges for c in p.binder])
    qT = np.concatenate([c.charges for c in p.target])

    treeB = cKDTree(xB)
    treeT = cKDTree(xT)
    ib, it, r = _pair_block(treeB, treeT, 15.0)
    if len(r):
        # de-duplicate (sparse_distance_matrix may emit symmetric duplicates
        # only for square matrices; cross trees should be unique, keep safe)
        order = np.lexsort((it, ib, r))
        ib, it, r = ib[order], it[order], r[order]
        keep = np.ones(len(r), bool)
        keep[1:] = ~((ib[1:] == ib[:-1]) & (it[1:] == it[:-1]) & (np.abs(r[1:] - r[:-1]) < 1e-7))
        ib, it, r = ib[keep], it[keep], r[keep]
    rb = bres[ib]; rt = tres[it]
    pv = p_var[rb, rt].astype(np.float64)
    r = r.astype(np.float64)
    reff = np.sqrt(r * r + 4.0)

    # ---- P1 Trap_var
    fcut = np.where(r <= 12.0, 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip(r - 12.0, 0.0, 3.0) / 3.0)))
    mask1 = (r >= 3.0) & (r <= 15.0)
    num1 = np.zeros(len(r), float)
    cB = chB[ib] > 0.5
    cT = chT[it] > 0.5
    for (ca, cb), (w, sig) in W_TRAP_VAR.items():
        m = cB[:, ca] & cT[:, cb] & mask1
        if np.any(m):
            g = np.exp(-(reff[m] / sig) ** 2)
            num1[m] += w * g
    x1 = float(np.sum(pv * fcut * num1) / (sum_c ** 0.75 + 1.0))

    # ---- P2 Chem_var
    mask2 = (r >= 2.5) & (r <= 8.0)
    g2 = np.exp(-(r * r) / 9.0)
    mval = np.zeros(len(r), float)
    for (ca, cb), w in M_CHEM.items():
        mval += np.where(cB[:, ca] & cT[:, cb] & mask2, w, 0.0)
    # HYDRO - side-chain DON/ACC penalty
    don_sc_B = (chB[:, CH_DON] > 0.5) & (~mainB)
    acc_sc_B = (chB[:, CH_ACC] > 0.5) & (~mainB)
    don_sc_T = (chT[:, CH_DON] > 0.5) & (~mainT)
    acc_sc_T = (chT[:, CH_ACC] > 0.5) & (~mainT)
    hydB = chB[:, CH_HYDRO] > 0.5
    hydT = chT[:, CH_HYDRO] > 0.5
    side_pen_T = (don_sc_T[it] | acc_sc_T[it])
    side_pen_B = (don_sc_B[ib] | acc_sc_B[ib])
    mval += np.where(hydB[ib] & side_pen_T & mask2, -0.4, 0.0)
    mval += np.where(hydT[it] & side_pen_B & mask2, -0.4, 0.0)
    mval = np.clip(mval, -1.0, 1.0)
    x2 = float(np.sum(pv * g2 * mval) / (np.sum(pv * g2 * np.abs(mval)) + 1.0))

    # ---- P3 MesoKin_var
    qprod = qB[ib] * qT[it]
    mask_e = (r >= 3.0) & (r <= 12.0) & (np.abs(qprod) > 0)
    u_elec = float(np.sum(pv[mask_e] * (-qprod[mask_e]) * np.exp(-r[mask_e] / 8.0) /
                          np.sqrt(r[mask_e] ** 2 + 4.0)) / (sum_c ** 0.5 + 1.0))
    mask_k = (r >= 5.0) & (r <= 15.0) & (np.abs(qprod) > 0)
    u_kon = float(np.sum(pv[mask_k] * (-qprod[mask_k]) * np.exp(-r[mask_k] / 8.0) /
                         r[mask_k]))
    donB = chB[:, CH_DON] > 0.5; accB = chB[:, CH_ACC] > 0.5
    donT = chT[:, CH_DON] > 0.5; accT = chT[:, CH_ACC] > 0.5
    hb = (r >= 2.4) & (r <= 3.8) & ((donB[ib] & accT[it]) | (accB[ib] & donT[it]))
    if np.any(hb):
        w_hb = np.exp(-((r[hb] - 3.0) / 0.8) ** 2)
        mids = 0.5 * (xB[ib[hb]] + xT[it[hb]])
        nonpolar = np.concatenate([(chB[:, CH_HYDRO] > 0.5) | (chB[:, CH_AROM] > 0.5),
                                   (chT[:, CH_HYDRO] > 0.5) | (chT[:, CH_AROM] > 0.5)])
        allc = np.vstack([xB, xT])[nonpolar]
        if len(allc):
            tree_np = cKDTree(allc)
            nc = tree_np.query_ball_point(mids, 6.5, return_length=True)
        else:
            nc = np.zeros(len(mids))
        w_wrap = 1.0 / (1.0 + np.exp(-(np.asarray(nc, float) - 12.0) / 4.0))
        u_koff = float(np.sum(pv[hb] * w_hb * w_wrap) / (sum_c ** 0.5 + 1.0))
    else:
        u_koff = 0.0

    # ---- P4 K_RB (pure 6-DoF rigid-body trap, no burial)
    total_q = float(q_var.sum(dtype=np.float64))
    if total_q > 0:
        wB = q_var.sum(axis=1).astype(np.float64)
        r0 = (wB @ cbB) / (total_q + 1e-8)
        Rg = math.sqrt(float(np.sum(wB * np.sum((cbB - r0) ** 2, axis=1)) / (total_q + 1e-8)) + 16.0)
        diff = cbT[None, :, :] - cbB[:, None, :]
        dist = np.linalg.norm(diff, axis=2)
        e = diff / (dist[..., None] + 1e-8)
        cross = np.cross(cbB[:, None, :] - r0[None, None, :], e)
        G = np.concatenate([e, cross / (Rg + 1e-8)], axis=2).reshape(-1, 6)
        qv = q_var.reshape(-1).astype(np.float64)
        H = (G * qv[:, None]).T @ G
        H = H / (total_q ** 0.85 + 1.0)
        sign, logdet = np.linalg.slogdet(H + 0.05 * np.eye(6))
        x4 = float(0.5 * logdet) if sign > 0 else float(0.5 * (np.linalg.eigvalsh(H + 0.05 * np.eye(6))).sum())
    else:
        x4 = 3.0 * math.log(0.05)

    # ---- clash count (bare coordinates)
    clash = 0
    if len(r):
        vdw_sum = radB[ib] + radT[it]
        clash = int(np.sum(r < 0.60 * vdw_sum))

    # ---- target CA coordinate + ESM vector
    caT = np.vstack([c.ca for c in p.target]).astype(np.float32)
    med_pae = float(np.median(sym))

    return dict(
        x1=x1, x2=x2, u_elec=u_elec, u_kon=u_kon, u_koff=u_koff, x4=x4,
        S_k=S_k, clash=clash, sum_c=sum_c, median_pae=med_pae,
        nB=nB, nT=nT, pbind=pbind.astype(np.float32),
        caT=caT, mu=p.target_mu.astype(np.float32),
        target_mu_cov=float(p.target_map_coverage),
        pae_mode=p.pae_mode,
        pae_changed=bool(p.pae_changed),
    )


def complex_feature_row(rec: Dict[str, Any], esm_cache: Dict[str, np.ndarray],
                        mode: str = "static") -> Dict[str, Any]:
    cov: Dict[str, Any] = {}
    p = parse_complex(rec, esm_cache, mode=mode, coverage_report=cov)
    out = compute_gap(p)
    out["mapping_ok"] = bool(p.mapping_ok)
    out["target_mu_cov"] = float(p.target_map_coverage)
    out["pae_mode"] = p.pae_mode
    out["esm_ok"] = bool(p.mapping_ok and p.target_map_coverage >= 1.0 - 1e-12)
    return out


# ---------------------------------------------------------------------------
# target manifold / group-level STILL v6.0
# ---------------------------------------------------------------------------
def _laplacian_from_distances(d: np.ndarray, cutoff: float = 8.0) -> csr_matrix:
    n = len(d)
    if n < 2:
        return csr_matrix((n, n))
    A = (np.asarray(d) <= cutoff).astype(np.float32)
    np.fill_diagonal(A, 0.0)
    deg = A.sum(axis=1)
    L = np.diag(deg) - A
    return csr_matrix(L)


def gnm_lplus_from_distances(d: np.ndarray, cutoff: float = 8.0) -> np.ndarray:
    n = len(d)
    K = min(20, max(0, n - 2))
    if K <= 0:
        return np.zeros(n, float)
    L = _laplacian_from_distances(d, cutoff)
    # request a few extra modes because disconnected graphs have >1 zero mode
    k_req = min(n - 1, K + 6)
    vals = vecs = None
    for attempt in range(3):
        try:
            vals, vecs = eigsh(L, k=k_req, sigma=-1e-5, which="LM", maxiter=2000, tol=1e-8)
            break
        except Exception:
            try:
                vals, vecs = eigsh(L, k=k_req, which="SM", maxiter=5000, tol=1e-8)
                break
            except Exception:
                k_req = max(1, k_req - 1)
    if vals is None:
        return np.zeros(n, float)
    order = np.argsort(vals)
    vals = vals[order]; vecs = vecs[:, order]
    nz = vals > 1e-6
    vals = vals[nz][:K]; vecs = vecs[:, nz][:, :K]
    if len(vals) == 0:
        return np.zeros(n, float)
    return (vecs ** 2 / vals[None, :]).sum(axis=1)


def gnm_lplus(coords: np.ndarray, cutoff: float = 8.0) -> np.ndarray:
    coords = np.asarray(coords, np.float32)
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    return gnm_lplus_from_distances(d, cutoff)


def consensus_target_distance(ca_list: List[np.ndarray], chunk_mem: int = 40_000_000) -> np.ndarray:
    n = len(ca_list)
    if n == 0:
        raise ValueError("empty consensus list")
    coords = np.stack(ca_list).astype(np.float32)
    N, nT, _ = coords.shape
    cons = np.empty((nT, nT), np.float64)
    if N == 1:
        d = np.linalg.norm(coords[0][:, None, :] - coords[0][None, :, :], axis=2)
        return d.astype(np.float64)
    c = max(1, min(nT, chunk_mem // max(1, (N * nT * 3 * 4))))
    for i0 in range(0, nT, c):
        i1 = min(nT, i0 + c)
        diff = coords[:, i0:i1, None, :] - coords[:, None, :, :]
        d = np.sqrt(np.sum(diff * diff, axis=3))
        cons[i0:i1, :] = np.median(d, axis=0)
        del diff, d
    return 0.5 * (cons + cons.T)


def _robust_scale(v: np.ndarray, ref: np.ndarray):
    med = float(np.median(ref))
    mad = float(np.median(np.abs(ref - med)))
    if mad < 1e-8:
        scale = float(np.std(ref))
        if not np.isfinite(scale) or scale < 1e-12:
            scale = 0.0
            return np.zeros_like(v, dtype=float), med, 0.0, "zero"
        return (v - med) / (scale + 1e-6), med, scale, "std"
    scale = 1.4826 * mad
    return (v - med) / (scale + 1e-6), med, scale, "mad"


def _asinh_z(z: np.ndarray) -> np.ndarray:
    return 2.0 * np.arcsinh(z / 2.0)


def finalize_group(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Given per-design intermediate rows for one target group, add P3/P5/final."""
    N = len(rows)
    if N == 0:
        return rows
    # ---------- S_conf for consensus manifold
    valid = [i for i, r in enumerate(rows) if r["sum_c"] > 0]
    if len(valid) < 3:
        conf = list(range(N))
    else:
        med = np.asarray([rows[i]["median_pae"] for i in valid], float)
        order = np.argsort(med, kind="stable")
        take = int(math.ceil(0.75 * len(valid)))
        conf = [valid[k] for k in order[:take]]
    ca_sel = [np.asarray(rows[i]["caT"], np.float32) for i in conf]
    nT = int(rows[0]["nT"])
    d_cons = consensus_target_distance(ca_sel)
    Lplus_cons = gnm_lplus_from_distances(d_cons, 8.0)

    # small-pool single-frame smoothing
    single_L = {}
    if N < 10:
        for i, r in enumerate(rows):
            single_L[i] = gnm_lplus(np.asarray(r["caT"], np.float32), 8.0)
        w_pool = N / (N + 5.0)
    else:
        w_pool = 0.0

    # D_epi over S_conf
    Pmat = np.stack([rows[i]["pbind"] for i in conf]).astype(np.float64)
    if len(conf) >= 2:
        norms = np.linalg.norm(Pmat, axis=1, keepdims=True) + 1e-8
        Pn = Pmat / norms
        gram = Pn @ Pn.T
        pairs = len(conf) * (len(conf) - 1) / 2.0
        sum_cos = (gram.sum() - np.trace(gram)) / 2.0
        D_epi = float(np.clip((pairs - sum_cos) / pairs, 0.0, 1.0))
    else:
        D_epi = 0.0
    alpha_epi = D_epi ** 2 / (D_epi ** 2 + 0.15 ** 2)

    # per-design P5
    for i, r in enumerate(rows):
        pbind = np.asarray(r["pbind"], float)
        w = pbind / (pbind.sum() + 1e-6)
        if N < 10:
            Lplus = (1.0 - w_pool) * Lplus_cons + w_pool * single_L[i]
        else:
            Lplus = Lplus_cons
        r["x5a"] = float(np.sum(w * (-np.log(np.clip(Lplus, 0.0, None) + 1e-6))))
        mu = np.asarray(r["mu"], float)
        r["x5b"] = float(np.sum(w * mu))
        r["_Lplus"] = None

    # ---------- S_ref and pillar standardization
    S = np.asarray([r["S_k"] for r in rows], float)
    Nref = min(N, max(25, int(math.ceil(0.5 * N))))
    ref_idx = np.argsort(-S, kind="stable")[:Nref]
    ref = np.asarray(ref_idx, int)

    # P3 inner standardization (Elec, Kon, Koff) on S_ref and correlation matrix
    chans = ["u_elec", "u_kon", "u_koff"]
    Zch = []
    for ch in chans:
        v = np.asarray([r[ch] for r in rows], float)
        z, _, _, _ = _robust_scale(v, v[ref])
        Zch.append(z)
    Zch = np.stack(Zch, axis=1)
    if len(ref) >= 2:
        R3 = np.corrcoef(Zch[ref].T)
        if not np.isfinite(R3).all():
            R3 = np.nan_to_num(R3, nan=0.0)
    else:
        R3 = np.eye(3)
    R3 = np.array(R3, float)
    for a in range(3):
        R3[a, a] = 1.0
        for b in range(3):
            if a != b:
                R3[a, b] = min(max(R3[a, b], 0.0), 0.95)
    d3 = float(np.sqrt(R3.sum()))
    if d3 < 1e-9:
        d3 = math.sqrt(3.0)
    x3 = Zch.sum(axis=1) / d3
    for i, r in enumerate(rows):
        r["x3"] = float(x3[i])

    pillar_names = ["x1", "x2", "x3", "x4", "x5a", "x5b"]
    Z = {}
    for nm in pillar_names:
        v = np.asarray([r[nm] for r in rows], float)
        z, _, _, mode = _robust_scale(v, v[ref])
        Z[nm] = _asinh_z(z)
    Zmat = np.stack([Z[nm] for nm in pillar_names], axis=1)

    alphas_zero = np.array([1.0, 1.0, 1.0, 1.0, alpha_epi, 0.0])
    alphas_full = np.array([1.0, 1.0, 1.0, 1.0, alpha_epi, alpha_epi])
    from scipy.special import logsumexp

    def soft_and(alphas):
        logw = np.where(alphas > 0, np.log(np.maximum(alphas, 1e-300)), -np.inf)[None, :]
        lognum = logsumexp(-0.5 * Zmat + logw, axis=1)
        return -2.0 * (lognum - math.log(float(alphas.sum())))

    Fz = soft_and(alphas_zero)
    Ff = soft_and(alphas_full)
    Zphys_zero, _, _, _ = _robust_scale(Fz, Fz[ref])
    Zphys_full, _, _, _ = _robust_scale(Ff, Ff[ref])

    # phase diagnostics from S
    q25, q90 = np.quantile(S, [0.25, 0.90])
    delta = float(q90 - q25)
    phi = float(np.mean(1.0 / (1.0 + np.exp(-(S - 0.65) / 0.08))))
    rho = float(phi / (1.0 + (delta / 0.22) ** 2))
    beta = 1.0 + 5.0 * (1.0 - rho)
    lam = 0.55 + 2.0 * rho
    clash_cap = 0.5 * np.tanh(np.asarray([r["clash"] for r in rows], float) / 3.0)
    final_zero = beta * np.log(S + 0.05) + lam * np.tanh(Zphys_zero / 2.0) - clash_cap
    final_full = beta * np.log(S + 0.05) + lam * np.tanh(Zphys_full / 2.0) - clash_cap

    for i, r in enumerate(rows):
        r["Z_phys_zero"] = float(Zphys_zero[i])
        r["Z_phys_full"] = float(Zphys_full[i])
        r["S_STILL_zero"] = float(final_zero[i])
        r["S_STILL_full"] = float(final_full[i])
        for nm, idx in zip(pillar_names, range(6)):
            r["z_" + nm] = float(Zmat[i, idx])
        r["D_epi"] = D_epi
        r["alpha_epi"] = alpha_epi
        r["Q25_S"] = float(q25); r["Q90_S"] = float(q90)
        r["Delta_S"] = delta; r["phi_sat"] = phi; r["rho_sat"] = rho
        r["beta_lock"] = beta; r["Lambda_phys"] = lam
        r["clash_cap"] = float(clash_cap[i])
        r["N_pool"] = N
        r["N_ref"] = Nref
    return rows

# ===========================================================================
# STILL v7.0 additions
# ===========================================================================
def direction_row_scores(pae_dir: np.ndarray, cut: float = 10.0) -> np.ndarray:
    """Per-row official ipSAE survival (same d0/cut as v6 S_k)."""
    valid = pae_dir < cut
    n = valid.sum(axis=1)
    d0 = calc_d0(n)
    ptm = 1.0 / (1.0 + (pae_dir / d0[:, None]) ** 2)
    return np.where(valid, ptm, 0.0).sum(axis=1) / np.maximum(n, 1)


def direction_info(pae: np.ndarray, nB: int, nT: int):
    bt = direction_row_scores(pae[:nB, nB:])
    tb = direction_row_scores(pae[nB:, :nB])
    S_bt = float(bt.max()) if len(bt) else 0.0
    S_tb = float(tb.max()) if len(tb) else 0.0
    S_k = float(min(S_bt, S_tb))
    mB = min(8, nB); mT = min(8, nT)
    topB = float(np.sort(bt)[-mB:].mean()) if mB > 0 else 0.0
    topT = float(np.sort(tb)[-mT:].mean()) if mT > 0 else 0.0
    S_multi = float(min(topB, topT))
    return dict(bt=bt, tb=tb, S_bt=S_bt, S_tb=S_tb, S_k=S_k, S_multi=S_multi)


def _pair_channel_sum(cB, cT, ib, it, r, mask, pv, pairs):
    """Sum pair channel contributions with per-class (weight, sigma)."""
    reff = np.sqrt(r * r + 4.0)
    num = np.zeros(len(r), float)
    for (ca, cb), (w, sig) in pairs:
        m = cB[:, ca] & cT[:, cb] & mask
        if np.any(m):
            num[m] += w * np.exp(-(reff[m] / sig) ** 2)
    return num


def compute_gap_v7(p: ParsedComplex) -> Dict[str, Any]:
    """Per-complex STILL v7.0 physical fields (all vectorized)."""
    nB, nT = p.nB, p.nT
    pae = p.pae
    pae_bt = pae[:nB, nB:].astype(np.float32)
    sym = 0.5 * (pae_bt + pae[nB:, :nB].T.astype(np.float32))
    pld_b = p.plddt[:nB]
    pld_t = p.plddt[nB:]
    p_var = (1.0 / (1.0 + (sym / 8.0) ** 2) * pld_b[:, None]).astype(np.float32)

    cbB = np.vstack([c.cb for c in p.binder])
    cbT = np.vstack([c.cb for c in p.target])
    caB = np.vstack([c.ca for c in p.binder])
    caT = np.vstack([c.ca for c in p.target])
    d_cb = np.linalg.norm(cbB[:, None, :] - cbT[None, :, :], axis=2)
    c_meso = (1.0 / (1.0 + np.exp((d_cb - 8.0) / 1.0))).astype(np.float32)
    q_var = (c_meso * p_var).astype(np.float32)
    sum_c = float(c_meso.sum(dtype=np.float64))
    pbind = 1.0 - np.exp(np.log1p(-np.clip(q_var, 0.0, 1.0 - 1e-12)).sum(axis=0))
    pbind = np.clip(pbind, 0.0, 1.0)
    pbind_b = 1.0 - np.exp(np.log1p(-np.clip(q_var, 0.0, 1.0 - 1e-12)).sum(axis=1))
    pbind_b = np.clip(pbind_b, 0.0, 1.0)

    di = direction_info(pae, nB, nT)
    S_k = di["S_k"]

    # P_anchor
    L_b = float(np.sum(pbind_b * pld_b) / (np.sum(pbind_b) + 1e-6))
    L_t = float(np.sum(pbind * pld_t) / (np.sum(pbind) + 1e-6))
    L_int = 0.5 * (L_b + L_t)
    x_anchor = float(np.log(di["S_multi"] + 0.05) + 2.0 * L_int)

    # atom views
    bres = np.concatenate([c.residx + off for off, c in zip(
        np.cumsum([0] + [c.n_res for c in p.binder[:-1]]), p.binder)])
    tres = np.concatenate([c.residx + off for off, c in zip(
        np.cumsum([0] + [c.n_res for c in p.target[:-1]]), p.target)])
    xB = np.vstack([c.coords for c in p.binder]); xT = np.vstack([c.coords for c in p.target])
    radB = np.concatenate([c.radii for c in p.binder]); radT = np.concatenate([c.radii for c in p.target])
    chB = np.vstack([c.channels for c in p.binder]); chT = np.vstack([c.channels for c in p.target])
    mainB = np.concatenate([c.mainchain for c in p.binder]); mainT = np.concatenate([c.mainchain for c in p.target])
    qB = np.concatenate([c.charges for c in p.binder]); qT = np.concatenate([c.charges for c in p.target])
    treeB = cKDTree(xB); treeT = cKDTree(xT)
    ib, it, r = _pair_block(treeB, treeT, 15.0)
    if len(r):
        order = np.lexsort((it, ib, r))
        ib, it, r = ib[order], it[order], r[order]
        keep = np.ones(len(r), bool)
        keep[1:] = ~((ib[1:] == ib[:-1]) & (it[1:] == it[:-1]) & (np.abs(r[1:] - r[:-1]) < 1e-7))
        ib, it, r = ib[keep], it[keep], r[keep]
    rb = bres[ib]; rt = tres[it]
    pv = p_var[rb, rt].astype(np.float64)
    r = r.astype(np.float64)
    mask1 = (r >= 3.0) & (r <= 15.0)
    fcut = np.where(r <= 12.0, 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip(r - 12.0, 0.0, 3.0) / 3.0)))
    cB = chB[ib] > 0.5; cT = chT[it] > 0.5

    # P1_dens: hydrophobic/aromatic vs polar/electrostatic/cation-pi
    hyd_pairs = [((CH_HYDRO, CH_HYDRO), (1.0, 5.5)), ((CH_AROM, CH_AROM), (1.0, 5.5)),
                 ((CH_HYDRO, CH_AROM), (1.0, 5.5)), ((CH_AROM, CH_HYDRO), (1.0, 5.5))]
    pol_pairs = [((CH_DON, CH_ACC), (1.5, 4.0)), ((CH_ACC, CH_DON), (1.5, 4.0)),
                 ((CH_POS, CH_NEG), (1.8, 6.0)), ((CH_NEG, CH_POS), (1.8, 6.0)),
                 ((CH_AROM, CH_POS), (1.2, 5.5)), ((CH_POS, CH_AROM), (1.2, 5.5)),
                 ((CH_POS, CH_POS), (-1.2, 6.0)), ((CH_NEG, CH_NEG), (-1.2, 6.0)),
                 ((CH_HYDRO, CH_POS), (-0.6, 4.5)), ((CH_POS, CH_HYDRO), (-0.6, 4.5)),
                 ((CH_HYDRO, CH_NEG), (-0.6, 4.5)), ((CH_NEG, CH_HYDRO), (-0.6, 4.5))]
    num_hyd = _pair_channel_sum(cB, cT, ib, it, r, mask1, pv, hyd_pairs)
    num_pol = _pair_channel_sum(cB, cT, ib, it, r, mask1, pv, pol_pairs)
    E_hyd = float(np.sum(pv * fcut * num_hyd))
    E_pol = float(np.sum(pv * fcut * num_pol))
    x1_dens = float((E_hyd + 2.0 * E_pol) / (sum_c + 4.0))

    # P3 Smooth: Elec/Kon same as v6; Koff with 4A-smooth HB and continuous wrap
    qprod = qB[ib] * qT[it]
    mask_e = (r >= 3.0) & (r <= 12.0) & (np.abs(qprod) > 0)
    u_elec = float(np.sum(pv[mask_e] * (-qprod[mask_e]) * np.exp(-r[mask_e] / 8.0) /
                          np.sqrt(r[mask_e] ** 2 + 4.0)) / (sum_c ** 0.5 + 1.0))
    mask_k = (r >= 5.0) & (r <= 15.0) & (np.abs(qprod) > 0)
    u_kon = float(np.sum(pv[mask_k] * (-qprod[mask_k]) * np.exp(-r[mask_k] / 8.0) / r[mask_k]))
    donB = chB[:, CH_DON] > 0.5; accB = chB[:, CH_ACC] > 0.5
    donT = chT[:, CH_DON] > 0.5; accT = chT[:, CH_ACC] > 0.5
    hb = (r >= 2.2) & (r <= 4.8) & ((donB[ib] & accT[it]) | (accB[ib] & donT[it]))
    if np.any(hb):
        rr = r[hb]
        fcut48 = np.where(rr <= 4.2, 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip((rr - 4.2) / 0.6, 0.0, 1.0))))
        w_hb = np.exp(-((rr - 3.0) / 1.4) ** 2) * fcut48
        mids = 0.5 * (xB[ib[hb]] + xT[it[hb]])
        nonpolar = np.concatenate([(chB[:, CH_HYDRO] > 0.5) | (chB[:, CH_AROM] > 0.5),
                                   (chT[:, CH_HYDRO] > 0.5) | (chT[:, CH_AROM] > 0.5)])
        allc = np.vstack([xB, xT])[nonpolar]
        if len(allc):
            tree_np = cKDTree(allc)
            tree_mid = cKDTree(mids)
            sdm = tree_mid.sparse_distance_matrix(tree_np, 9.5, output_type="coo_matrix")
            rows_mid = np.asarray(sdm.row, int); dist_mid = np.asarray(sdm.data, float)
            if len(dist_mid):
                sig = 1.0 / (1.0 + np.exp(-(6.5 - dist_mid) / 1.0))
                nc = np.bincount(rows_mid, weights=sig, minlength=len(mids))
            else:
                nc = np.zeros(len(mids))
        else:
            nc = np.zeros(len(mids))
        w_wrap = 1.0 / (1.0 + np.exp(-(np.asarray(nc, float) - 12.0) / 4.0))
        u_koff = float(np.sum(pv[hb] * w_hb * w_wrap) / (sum_c ** 0.5 + 1.0))
    else:
        u_koff = 0.0

    # P4 K_RB (same as v6)
    total_q = float(q_var.sum(dtype=np.float64))
    if total_q > 0:
        wB = q_var.sum(axis=1).astype(np.float64)
        r0 = (wB @ cbB) / (total_q + 1e-8)
        Rg = math.sqrt(float(np.sum(wB * np.sum((cbB - r0) ** 2, axis=1)) / (total_q + 1e-8)) + 16.0)
        diff = cbT[None, :, :] - cbB[:, None, :]
        dist = np.linalg.norm(diff, axis=2)
        e = diff / (dist[..., None] + 1e-8)
        cross = np.cross(cbB[:, None, :] - r0[None, None, :], e)
        G = np.concatenate([e, cross / (Rg + 1e-8)], axis=2).reshape(-1, 6)
        qv = q_var.reshape(-1).astype(np.float64)
        H = (G * qv[:, None]).T @ G
        H = H / (total_q ** 0.85 + 1.0)
        sign, logdet = np.linalg.slogdet(H + 0.05 * np.eye(6))
        x4 = float(0.5 * logdet) if sign > 0 else float(0.5 * (np.linalg.eigvalsh(H + 0.05 * np.eye(6))).sum())
    else:
        x4 = 3.0 * math.log(0.05)

    # P_bb: cross-chain CA-CA < 2.8 A
    tree_caB = cKDTree(caB); tree_caT = cKDTree(caT)
    n_bb = int(tree_caB.count_neighbors(tree_caT, 2.8))
    p_bb = float(0.5 * math.tanh(n_bb / 2.0))

    return dict(
        x1_dens=x1_dens, E_hyd=E_hyd, E_pol=E_pol,
        u_elec=u_elec, u_kon=u_kon, u_koff_smooth=u_koff,
        x4=x4, x_anchor=x_anchor, S_multi=di["S_multi"], L_int=L_int,
        S_k=S_k, S_bt=di["S_bt"], S_tb=di["S_tb"],
        n_bb=n_bb, p_bb=p_bb, sum_c=sum_c,
        median_pae=float(np.median(sym)), nB=nB, nT=nT,
        pbind=pbind.astype(np.float32), pbind_binder=pbind_b.astype(np.float32),
        plddt_binder=pld_b.astype(np.float32), plddt_target=pld_t.astype(np.float32),
        caT=caT.astype(np.float32), mu=p.target_mu.astype(np.float32),
        target_chain_seqs=[c.seq for c in p.target],
        target_chain_lens=[c.n_res for c in p.target],
        target_mu_cov=float(p.target_map_coverage),
        pae_mode=p.pae_mode, pae_changed=bool(p.pae_changed),
    )


def complex_feature_row_v7(rec: Dict[str, Any], esm_cache: Dict[str, np.ndarray], mode: str = "static") -> Dict[str, Any]:
    p = parse_complex(rec, esm_cache, mode=mode)
    out = compute_gap_v7(p)
    out["esm_ok"] = bool(p.mapping_ok and p.target_map_coverage >= 1.0 - 1e-12)
    return out


def eb_scale_standardize(x: np.ndarray, ref: np.ndarray, global_mad: float):
    """v7 empirical-Bayes scale standardization; returns z, ztilde, med, scale."""
    x = np.asarray(x, float); ref = np.asarray(ref, float)
    med = float(np.median(ref))
    local = float(1.4826 * np.median(np.abs(ref - med)))
    N = len(ref)
    sig = (N * local + 10.0 * float(global_mad)) / (N + 10.0)
    if not np.isfinite(sig) or sig < 1e-8:
        sig = max(1e-8, float(global_mad))
    z = (x - med) / (sig + 1e-6)
    return z, _asinh_z(z), med, sig


def head_phase(S: np.ndarray):
    """v7 head-ensemble saturation and two-phase parameters."""
    S = np.asarray(S, float); N = len(S)
    order = np.argsort(-S, kind="stable")
    K = min(N, max(15, min(40, int(math.ceil(0.25 * N)))))
    sh = S[order[:K]]
    delta = float(np.quantile(sh, 0.90) - np.quantile(sh, 0.25))
    phi = float(np.mean(1.0 / (1.0 + np.exp(-(sh - 0.65) / 0.08))))
    rho = float((N / (N + 6.0)) * phi / (1.0 + (delta / 0.18) ** 2))
    beta = 1.2 + 4.3 * (1.0 - rho)
    lam = 0.85 + 2.15 * rho
    return dict(K_head=K, Delta_head=delta, phi_head=phi, rho_sat_head=rho, beta_lock=beta, Lambda_phys=lam)


def p3_fusion(rows: List[Dict[str, Any]], ref: np.ndarray, global_mads: Dict[str, float]):
    """Target-level P3_smooth fusion from u_elec/u_kon/u_koff_smooth."""
    import math as _m
    from scipy.special import logsumexp
    chans = ["u_elec", "u_kon", "u_koff_smooth"]
    Z = []
    for ch in chans:
        v = np.asarray([r[ch] for r in rows], float)
        z, _, _, _ = eb_scale_standardize(v, v[ref], global_mads[ch])
        Z.append(z)
    Z = np.stack(Z, axis=1)
    if len(ref) >= 2:
        R3 = np.corrcoef(Z[ref].T)
        if not np.isfinite(R3).all():
            R3 = np.nan_to_num(R3, nan=0.0)
    else:
        R3 = np.eye(3)
    R3 = np.array(R3, float)
    for a in range(3):
        R3[a, a] = 1.0
        for b in range(3):
            if a != b:
                R3[a, b] = min(max(R3[a, b], 0.0), 0.95)
    d3 = float(np.sqrt(R3.sum()))
    if d3 < 1e-9:
        d3 = _m.sqrt(3.0)
    return Z.sum(axis=1) / d3, R3


def soft_and_from_ztilde(Zmat: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    from scipy.special import logsumexp
    alphas = np.asarray(alphas, float)
    logw = np.where(alphas > 0, np.log(np.maximum(alphas, 1e-300)), -np.inf)[None, :]
    lognum = logsumexp(-0.5 * Zmat + logw, axis=1)
    return -2.0 * (lognum - math.log(float(alphas.sum())))


def construct_p5_excess(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compute P5_excess for one construct group using its consensus target manifold.

    All target chains in the current data are homologous identical copies; the
    consensus C-beta contact profile is averaged across copies before the
    sequence-level ESM burial regression.
    """
    if not rows:
        return rows
    # S_conf (construct level, v6 definition)
    valid = [i for i, r in enumerate(rows) if r["sum_c"] > 0]
    if len(valid) < 3:
        conf = list(range(len(rows)))
    else:
        med = np.asarray([rows[i]["median_pae"] for i in valid], float)
        order = np.argsort(med, kind="stable")
        take = int(math.ceil(0.75 * len(valid)))
        conf = [valid[k] for k in order[:take]]
    D = consensus_target_distance([np.asarray(rows[i]["caT"], np.float32) for i in conf])
    lens = [int(x) for x in rows[0]["target_chain_lens"]]
    seqs = list(rows[0]["target_chain_seqs"])
    if len(lens) != len(seqs) or sum(lens) != D.shape[0]:
        raise ValueError("target chain boundaries inconsistent with consensus matrix")
    if len(set(seqs)) != 1:
        raise ValueError("construct_p5_excess expects homologous identical target chains")
    L = lens[0]
    # CN per copy block, averaged across copies
    cns = []
    starts = np.cumsum([0] + lens[:-1])
    for st in starts:
        en = st + L
        Db = D[st:en, st:en]
        cn = (Db <= 10.0).sum(axis=1).astype(float) - 1.0
        cns.append(cn)
    cn_avg = np.mean(np.stack(cns), axis=0)
    # Construct-level epitope diversity (same Pbind length within a construct).
    if len(conf) >= 2:
        P = np.stack([np.asarray(rows[i]["pbind"], float) for i in conf])
        norms = np.linalg.norm(P, axis=1, keepdims=True) + 1e-8
        Pn = P / norms
        gram = Pn @ Pn.T
        pairs = len(conf) * (len(conf) - 1) / 2.0
        sumcos = (gram.sum() - np.trace(gram)) / 2.0
        d_epi_c = float(np.clip((pairs - sumcos) / pairs, 0.0, 1.0))
    else:
        d_epi_c = 0.0
    # ESM negative-entropy vector for this chain (same for all copies)
    mu_full = np.asarray(rows[0]["mu"], float)
    mu = mu_full[:L]
    ok = np.isfinite(mu) & np.isfinite(cn_avg)
    if ok.sum() < 3:
        excess = np.zeros(L, float)
    else:
        a, b = np.polyfit(cn_avg[ok], mu[ok], 1)
        excess = mu - (a * cn_avg + b)
    excess_full = np.tile(excess, len(lens))
    for r in rows:
        pb = np.asarray(r["pbind"], float)
        r["x5ex"] = float(np.sum(pb * excess_full) / (np.sum(pb) + 1e-6))
        r["D_epi_construct"] = d_epi_c
        r["alpha_epi_construct"] = d_epi_c ** 2 / (d_epi_c ** 2 + 0.15 ** 2)
        r["cn_esm"] = cn_avg.astype(np.float32)
        r["esm_excess"] = excess.astype(np.float32)
        r["target_chain_seqs"] = seqs
        r["target_chain_lens"] = lens
    return rows
