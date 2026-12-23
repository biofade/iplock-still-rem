# -*- coding: utf-8 -*-
"""Module 3: IL6R domain / C-terminal stalk / N-glycosylation / epitope audit."""
import sys, re, json
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, r"D:\dsh\cache\tmp\il6r_postmortem_deps")
import gemmi
from scipy.spatial import cKDTree
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster

COFOLD = Path(r"D:\dsh\downloads\IL6R_cofold_2026-12-19")
EXP = Path(r"D:\dsh\downloads\paper3_supplement_experiments\exp5_il6r_postmortem")
RES = EXP / "results"
RESULTS = COFOLD / "boltz_results"
MAN = pd.read_csv(COFOLD / "manifest.csv", encoding="utf-8-sig")
M = pd.read_csv(RES / "il6r_96_master_table.csv", encoding="utf-8-sig")
TARGET = MAN.iloc[0]["target_sequence"]
AA3 = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V','MSE':'M'}


def chain_atoms(model, cid):
    chain = None
    for c in model:
        if c.name == cid:
            chain = c; break
    if chain is None:
        return None
    coords, resids, resnames, names = [], [], [], []
    for r in chain:
        rn = r.name.upper()
        if rn not in AA3:
            continue
        for a in r:
            if a.element.name.upper() == "H":
                continue
            coords.append([a.pos.x, a.pos.y, a.pos.z])
            resids.append(int(r.seqid.num))
            resnames.append(rn)
            names.append(a.name.upper())
    return dict(coords=np.asarray(coords, float), resids=np.asarray(resids, int),
                resnames=resnames, names=names)


def glyco_sites(seq):
    out = []
    for m in re.finditer(r"(?=(N[^P][ST]))", seq):
        p = m.start() + 1
        out.append(dict(target_pos=p, uniprot_pos=p + 19, motif=seq[m.start():m.start() + 3]))
    return out

GLYCO = glyco_sites(TARGET)
# known UniProt P08887 N-glycosylation sites (from UniProt annotation / verified motifs)
KNOWN_GLYCO = {55, 93, 221, 245, 350}
for g in GLYCO:
    g["known_uniprot"] = g["uniprot_pos"] in KNOWN_GLYCO
pd.DataFrame(GLYCO).to_csv(RES / "il6r_glyco_sites.csv", index=False)
print("glyco sites", GLYCO)

# ---- 8D82 reference interface sites (IL-6 and gp130 on IL6R) ----
ref_pdb = COFOLD / "reference_pdb" / "8D82.pdb"
st8 = gemmi.read_structure(str(ref_pdb))
m8 = st8[0]
c_il6r = chain_atoms(m8, "C")
sites = {}
for other, label in [("D", "IL6"), ("A", "gp130")]:
    co = chain_atoms(m8, other)
    if co is None:
        sites[label] = set(); continue
    tree_c = cKDTree(c_il6r["coords"]); tree_o = cKDTree(co["coords"])
    sdm = tree_c.sparse_distance_matrix(tree_o, 4.5, output_type="coo_matrix")
    rc = c_il6r["resids"][np.asarray(sdm.row, int)]
    sites[label] = set(int(x - 19) for x in rc)  # target position (UniProt - 19)
    print(label, "ref contact positions", sorted(sites[label]))
pd.DataFrame({
    "site": ["IL6", "gp130"],
    "uniprot_residues": [",".join(map(str, sorted(x + 19 for x in sites[s]))) for s in ["IL6", "gp130"]],
    "target_positions": [",".join(map(str, sorted(sites[s]))) for s in ["IL6", "gp130"]],
    "n_residues": [len(sites[s]) for s in ["IL6", "gp130"]],
}).to_csv(RES / "reference_8d82_interface_sites.csv", index=False)

audit = []
sets = {}
for row in MAN.itertuples(index=False):
    job = row.job_id
    cif = RESULTS / job / f"{job}_model_0.cif"
    st = gemmi.read_structure(str(cif))
    model = st[0]
    A = chain_atoms(model, "A")
    B = chain_atoms(model, "B")
    treeA = cKDTree(A["coords"]); treeB = cKDTree(B["coords"])
    sdm = treeA.sparse_distance_matrix(treeB, 4.5, output_type="coo_matrix")
    ia = np.asarray(sdm.row, int); ib = np.asarray(sdm.col, int)
    target_pos = B["resids"][ib]
    binder_pos = A["resids"][ia]
    contact_set = set(int(x) for x in target_pos)
    sets[job] = contact_set
    tcount = np.bincount(target_pos, minlength=337)
    total_pairs = int(len(ia))
    # domains (target positions; UniProt = pos + 19)
    domains = {"D1_20_112": (1, 93), "D2_113_215": (94, 196), "D3_216_320": (197, 301),
               "stalk_321_355": (302, 336), "stalk_332_355": (313, 336), "stalk_345_355": (326, 336)}
    rec = {"job_id": job, "n_interface_residues_B": len(contact_set),
           "n_interface_residues_A": len(set(int(x) for x in binder_pos)),
           "n_interface_atom_pairs": total_pairs}
    for dname, (lo, hi) in domains.items():
        res_in = [x for x in contact_set if lo <= x <= hi]
        atom_in = int(tcount[lo:hi + 1].sum())
        rec[f"contacts_{dname}_res"] = len(res_in)
        rec[f"frac_{dname}_res"] = (len(res_in) / len(contact_set)) if contact_set else 0.0
        rec[f"frac_{dname}_atom"] = (atom_in / total_pairs) if total_pairs else 0.0
    rec["stalk_frac_res_gt331"] = rec["frac_stalk_332_355_res"]
    rec["stalk_frac_atom_gt331"] = rec["frac_stalk_332_355_atom"]
    # IL6/gp130 overlap
    for sname in ["IL6", "gp130"]:
        num = len(contact_set & sites[sname])
        rec[f"contacts_{sname}_site_n"] = num
        rec[f"frac_contacts_in_{sname}_site"] = (num / len(contact_set)) if contact_set else 0.0
    # glycosylation distances
    for g in GLYCO:
        pos = g["target_pos"]
        coords = []
        for r in model:
            pass
        # find residue in B chain by seqid; direct from CIF via chain B
        chainB = None
        for c in model:
            if c.name == "B":
                chainB = c; break
        coords = []
        if chainB is not None:
            for r in chainB:
                if int(r.seqid.num) != pos:
                    continue
                for a in r:
                    if a.name.upper() in ("ND2", "CG"):
                        coords.append([a.pos.x, a.pos.y, a.pos.z])
                break
        if not coords:
            # fallback CA
            if chainB is not None:
                for r in chainB:
                    if int(r.seqid.num) != pos:
                        continue
                    for a in r:
                        if a.name.upper() == "CA":
                            coords.append([a.pos.x, a.pos.y, a.pos.z])
                    break
        if coords:
            dmin = min(float(treeA.query(np.asarray(x, float))[0]) for x in coords)
        else:
            dmin = np.nan
        rec[f"glyco_dist_N{g['uniprot_pos']}"] = dmin
    ds = [rec[f"glyco_dist_N{g['uniprot_pos']}"] for g in GLYCO if np.isfinite(rec.get(f"glyco_dist_N{g['uniprot_pos']}", np.nan))]
    if ds:
        closest_i = int(np.nanargmin([rec[f"glyco_dist_N{g['uniprot_pos']}"] for g in GLYCO]))
        rec["min_glyco_dist"] = float(np.nanmin(ds))
        rec["closest_glyco_site_uniprot"] = GLYCO[closest_i]["uniprot_pos"]
    else:
        rec["min_glyco_dist"] = np.nan; rec["closest_glyco_site_uniprot"] = np.nan
    rec["glyco_conflict_lt6"] = bool(rec["min_glyco_dist"] < 6.0) if np.isfinite(rec["min_glyco_dist"]) else False
    rec["glyco_occlusion_lt8"] = bool(rec["min_glyco_dist"] < 8.0) if np.isfinite(rec["min_glyco_dist"]) else False
    rec["glyco_occlusion_lt10"] = bool(rec["min_glyco_dist"] < 10.0) if np.isfinite(rec["min_glyco_dist"]) else False
    audit.append(rec)

A = pd.DataFrame(audit)

# ---- Jaccard epitope clustering (96x96) ----
jobs = list(MAN["job_id"])
J = np.zeros((len(jobs), len(jobs)))
for i, ji in enumerate(jobs):
    sj = sets[ji]
    for k, jk in enumerate(jobs):
        sk = sets[jk]
        u = len(sj | sk)
        J[i, k] = (len(sj & sk) / u) if u else 0.0
Jdf = pd.DataFrame(J, index=jobs, columns=jobs)
Jdf.to_csv(RES / "epitope_jaccard_matrix.csv")
# average-linkage on Jaccard distance, cluster at similarity >= 0.5
D = np.clip(1.0 - J, 0.0, 1.0)
np.fill_diagonal(D, 0.0)
Z = linkage(squareform(D, checks=False), method="average")
clusters = fcluster(Z, t=0.5, criterion="distance")
A["epitope_cluster"] = clusters
A["epitope_nn_job"] = ""
A["epitope_nn_jaccard"] = np.nan
for i, job in enumerate(jobs):
    row = J[i].copy()
    row[i] = -1
    k = int(np.argmax(row))
    A.loc[A["job_id"] == job, "epitope_nn_job"] = jobs[k]
    A.loc[A["job_id"] == job, "epitope_nn_jaccard"] = float(row[k])

# Merge audit into master and write files
merge_cols = [c for c in A.columns if c != "job_id"]
M = M.drop(columns=[c for c in merge_cols if c in M.columns], errors="ignore")
M = M.merge(A, on="job_id", how="left")
# high-iPTM zero-hit cards definition
M = M.copy()
M["high_iptm_zero_hit"] = (M["kd_status"] == "zero") & (pd.to_numeric(M["ipTM"], errors="coerce") >= 0.75)
M["is_batch1_top4_miniprotein"] = M["job_id"].isin(["b1_Prot14", "b1_Prot7", "b1_Prot17", "b1_Prot1"])
M.to_csv(RES / "il6r_96_master_table.csv", index=False)
A.to_csv(RES / "il6r_epitope_glycan_stalk_audit.csv", index=False)

# cluster summary
cs = M.groupby("epitope_cluster").agg(
    n=("job_id", "size"), median_ipTM=("ipTM", "median"), median_ipLock=("ipLock", "median"),
    median_STILL_REM=("S_STILL_REM", "median"), median_stalk_frac_gt331=("stalk_frac_res_gt331", "median"),
    median_min_glyco_dist=("min_glyco_dist", "median"),
    n_high_iptm_zero_hit=("high_iptm_zero_hit", "sum"),
    job_ids=("job_id", lambda x: ",".join(x)),
).reset_index()
cs.to_csv(RES / "epitope_cluster_summary.csv", index=False)

# high-iPTM zero-hit cards
card_cols = ["job_id", "batch", "binder_class", "length", "kd_raw", "kd_uM", "kd_status", "expressed_bool",
             "ipTM", "iptm_asym", "ipLock", "STILL_v2_all96", "S_STILL_REM", "S_STILL_REM_uniform",
             "S_hot", "S_harm", "S_spec", "S_pre", "S_bt", "S_tb", "S_bt_minus_S_tb",
             "z_REM", "z_elec", "z_dewet", "z_chem_mean", "n_unsat_buried_polar", "n_unsat_buried_charged",
             "n_buried_polar", "wrap_hbond_term", "n_interface_salt_bridges_res_pairs",
             "n_interface_salt_bridges_atom_pairs", "interface_hbonds", "interface_hbonds_galatea",
             "interface_salt_bridges_galatea", "E_trap_raw", "E_polar_raw", "n_bb",
             "n_clashes", "n_clashes_1p5A_galatea", "pI", "net_q_pH7.4", "arom_pct", "GRAVY",
             "scaffold_type", "has_W103_WGQGT", "ddg_rank",
             "n_interface_residues_B", "frac_D1_20_112_res", "frac_D2_113_215_res",
             "frac_D3_216_320_res", "stalk_frac_res_gt331", "stalk_frac_345_355_res",
             "min_glyco_dist", "closest_glyco_site_uniprot", "glyco_conflict_lt6", "glyco_occlusion_lt8",
             "glyco_occlusion_lt10", "frac_contacts_in_IL6_site", "frac_contacts_in_gp130_site",
             "epitope_cluster", "epitope_nn_job", "epitope_nn_jaccard", "is_batch1_top4_miniprotein"]
cards = M[M["high_iptm_zero_hit"]].sort_values("ipTM", ascending=False)
cards[[c for c in card_cols if c in cards.columns]].to_csv(RES / "high_iptm_false_positive_cards.csv", index=False)
M.to_csv(RES / "il6r_96_master_table.csv", index=False)
print("audit rows", len(A), "clusters", len(set(clusters)), "high_iptm_zero_hit", len(cards))
print(cs.to_string(index=False))
print("wrote", RES / "il6r_epitope_glycan_stalk_audit.csv")
print("wrote", RES / "high_iptm_false_positive_cards.csv")
