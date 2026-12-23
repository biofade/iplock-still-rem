"""Frozen chemical tables for STILL-REM (STILL v3.0).

Six residue-level channels over side-chain chemistry:
    HYDRO, AROM, DON, ACC, POS, NEG
These are the coarse-grained 0/1 residue features c_u required by the
Analytical Random Energy Model; backbone atoms do not enter c_u.
"""
AA_ORDER = ['ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
            'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL']
AA3_TO_1 = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q',
    'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K',
    'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W',
    'TYR': 'Y', 'VAL': 'V', 'MSE': 'M',
}

# channel order: HYDRO, AROM, DON, ACC, POS, NEG
C_U = {
    'ALA': [1, 0, 0, 0, 0, 0],
    'ARG': [1, 0, 1, 0, 1, 0],
    'ASN': [1, 0, 1, 1, 0, 0],
    'ASP': [1, 0, 0, 1, 0, 1],
    'CYS': [1, 0, 0, 0, 0, 0],
    'GLN': [1, 0, 1, 1, 0, 0],
    'GLU': [1, 0, 0, 1, 0, 1],
    'GLY': [0, 0, 0, 0, 0, 0],
    'HIS': [1, 1, 1, 1, 1, 0],
    'ILE': [1, 0, 0, 0, 0, 0],
    'LEU': [1, 0, 0, 0, 0, 0],
    'LYS': [1, 0, 1, 0, 1, 0],
    'MET': [1, 0, 0, 0, 0, 0],
    'PHE': [1, 1, 0, 0, 0, 0],
    'PRO': [1, 0, 0, 0, 0, 0],
    'SER': [1, 0, 1, 1, 0, 0],
    'THR': [1, 0, 1, 1, 0, 0],
    'TRP': [1, 1, 1, 0, 0, 0],
    'TYR': [1, 1, 1, 1, 0, 0],
    'VAL': [1, 0, 0, 0, 0, 0],
}

# residue net charge assembled from still_v6_core POS_CHARGE / NEG_CHARGE
Q_U = {
    'ALA': 0.0, 'ARG': 1.0, 'ASN': 0.0, 'ASP': -1.0, 'CYS': 0.0,
    'GLN': 0.0, 'GLU': -1.0, 'GLY': 0.0, 'HIS': 0.3, 'ILE': 0.0,
    'LEU': 0.0, 'LYS': 1.0, 'MET': 0.0, 'PHE': 0.0, 'PRO': 0.0,
    'SER': 0.0, 'THR': 0.0, 'TRP': 0.0, 'TYR': 0.0, 'VAL': 0.0,
}

# Tien et al. 2013 MaxASA (A^2)
MAXASA = {
    'ALA': 129.0, 'ARG': 274.0, 'ASN': 195.0, 'ASP': 193.0, 'CYS': 167.0,
    'GLN': 225.0, 'GLU': 223.0, 'GLY': 104.0, 'HIS': 224.0, 'ILE': 197.0,
    'LEU': 201.0, 'LYS': 236.0, 'MET': 224.0, 'PHE': 240.0, 'PRO': 159.0,
    'SER': 155.0, 'THR': 172.0, 'TRP': 285.0, 'TYR': 263.0, 'VAL': 174.0,
}

# Formal-charge residue set used for gamma in the dewet term
GAMMA2_RES = {'ARG', 'LYS', 'ASP', 'GLU'}


def cu_matrix(aa_list):
    import numpy as np
    return np.asarray([C_U.get(a, [0, 0, 0, 0, 0, 0]) for a in aa_list], dtype=float)


def q_vector(aa_list):
    import numpy as np
    return np.asarray([Q_U.get(a, 0.0) for a in aa_list], dtype=float)
