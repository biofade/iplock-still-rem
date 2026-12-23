# -*- coding: utf-8 -*-
import sys, re
sys.path.insert(0, r"D:\dsh\cache\tmp\il6r_postmortem_deps")
import gemmi, numpy as np
from scipy.spatial import cKDTree
p = r"D:\dsh\downloads\IL6R_cofold_2026-12-19\reference_pdb\8D82.pdb"
st = gemmi.read_structure(p); m = st[0]
chains = {c.name: c for c in m}
AA3 = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V','MSE':'M'}
def atoms(chain):
    out = []
    for r in chain:
        if r.name not in AA3: continue
        for a in r:
            if a.element.name.upper() == 'H': continue
            out.append((r.seqid.num, np.array([a.pos.x,a.pos.y,a.pos.z])))
    return out
il6r = atoms(chains['C'])
coords_c = np.array([x for _,x in il6r]); res_c = np.array([r for r,_ in il6r])
tree_c = cKDTree(coords_c)
for other in ['D','A','H','E']:
    if other not in chains: continue
    o = atoms(chains[other])
    if not o: continue
    coords_o = np.array([x for _,x in o])
    tree_o = cKDTree(coords_o)
    # pairs within 4.5: use sparse distance matrix
    sdm = tree_c.sparse_distance_matrix(tree_o, 4.5, output_type='coo_matrix')
    res_il6r = set(res_c[np.asarray(sdm.row, int)].tolist())
    print('chain C vs', other, 'contact residues', len(res_il6r), sorted(res_il6r)[:80])
import csv
rows=list(csv.DictReader(open(r"D:\dsh\downloads\IL6R_cofold_2026-12-19\manifest.csv",encoding='utf-8-sig')))
t=rows[0]['target_sequence']
print('target len', len(t))
for mm in re.finditer(r'(?=(N[^P][ST]))', t):
    pos=mm.start()+1
    print('N-X-S/T at target pos', pos, 'uniprot', pos+19, t[mm.start():mm.start()+3])
