"""STILL-REM (STILL v3.0) core, following the user's final mathematical form.

Modules:
  1. S_pre and four-scale S_loc (raw intra-binder PAE direction)
  2. Analytical REM capture enthalpy z_REM (six-channel residue field)
  3. Analytical REM Debye electrostatics z_elec
  4. Water-dewet equilibrium z_dewet (intra+inter H-bond satisfaction)
  5. S_STILL-REM = S_loc + alpha*z_chem_mean - beta*tanh(n_bb/2)
"""
import sys, math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

try:
    from . import still_v6_core as v6
    from . import iplock_minimal as _ip
    from .still_v6_core import W_TRAP_VAR, CH_HYDRO, CH_AROM, CH_DON, CH_ACC, CH_POS, CH_NEG
    from .rem_config import AA_ORDER, C_U, Q_U, GAMMA2_RES, cu_matrix, q_vector
except ImportError:
    import still_v6_core as v6
    import iplock_minimal as _ip
    from still_v6_core import W_TRAP_VAR, CH_HYDRO, CH_AROM, CH_DON, CH_ACC, CH_POS, CH_NEG
    from rem_config import AA_ORDER, C_U, Q_U, GAMMA2_RES, cu_matrix, q_vector

ALPHA = 0.05
BETA_CLASH = 0.10
EPS = 0.05


def _target_order_lite(targets, binder):
    """Permutation-invariant target order without an all-atom target x binder distance.

    The stock still_v6_core._target_order allocates target_atoms x binder_atoms
    x 3, which is hundreds of MiB for the largest targets.  STILL-REM sums over
    target residues, so any fixed chain order is equivalent; use chain id.
    """
    return sorted(targets, key=lambda c: c.id)


# installed before any parse_complex call
v6._target_order = _target_order_lite


def load_p0(path=None):
    import pandas as pd
    p = Path(path) if path else Path(__file__).resolve().parent / 'p0_independent_surface.csv'
    d = pd.read_csv(p)
    d = d.set_index('aa').loc[AA_ORDER].reset_index()
    return d


def p0_arrays(df):
    p0 = df['p0'].to_numpy(float)
    p0 = p0 / p0.sum()
    Q = q_vector(AA_ORDER)
    Q0 = float(p0 @ Q)
    VQ0 = float(p0 @ ((Q - Q0) ** 2))
    return p0, Q, Q0, VQ0


def _res_cu(resnames):
    return cu_matrix([r.upper().replace('MSE', 'MET') for r in resnames])


def _res_q(resnames):
    return q_vector([r.upper().replace('MSE', 'MET') for r in resnames])


def _atom_arrays(p):
    xB = np.vstack([c.coords for c in p.binder])
    xT = np.vstack([c.coords for c in p.target])
    chB = np.vstack([c.channels for c in p.binder])
    chT = np.vstack([c.channels for c in p.target])
    qB = np.concatenate([c.charges for c in p.binder])
    qT = np.concatenate([c.charges for c in p.target])
    resB, resT = [], []
    namesB, namesT = [], []
    off = 0
    for c in p.binder:
        resB.append(c.residx + off); namesB.extend(c.resnames); off += c.n_res
    off = 0
    for c in p.target:
        resT.append(c.residx + off); namesT.extend(c.resnames); off += c.n_res
    resB = np.concatenate(resB) if resB else np.zeros(0, int)
    resT = np.concatenate(resT) if resT else np.zeros(0, int)
    return dict(xB=xB, xT=xT, chB=chB, chT=chT, qB=qB, qT=qT, resB=resB, resT=resT,
                namesB=namesB, namesT=namesT)


def _z_dewet(p, p_var_matrix, qmat, aux):
    xB, xT = aux['xB'], aux['xT']
    chB, chT = aux['chB'], aux['chT']
    qB, qT = aux['qB'], aux['qT']
    nB_at = len(xB); nT_at = len(xT)
    x = np.vstack([xB, xT]); ch = np.vstack([chB, chT])
    qa = np.concatenate([qB, qT]); res = np.concatenate([aux['resB'], aux['resT'] + p.nB])
    names = aux['namesB'] + aux['namesT']
    don = ch[:, CH_DON] > 0.5
    acc = ch[:, CH_ACC] > 0.5
    polar = (don | acc | (ch[:, CH_POS] > 0.5) | (ch[:, CH_NEG] > 0.5))
    nonpolar = (ch[:, CH_HYDRO] > 0.5) | (ch[:, CH_AROM] > 0.5)
    # interface participation probabilities at atom level
    tilde = np.zeros(len(x))
    qb = qmat.max(axis=1) if qmat.size else np.zeros(p.nB)
    qt = qmat.max(axis=0) if qmat.size else np.zeros(p.nT)
    tilde[:nB_at] = qb[aux['resB']]
    tilde[nB_at:] = qt[aux['resT']]
    # all-complex H-bond/salt-bridge satisfaction
    tree = cKDTree(x)
    pairs = tree.query_pairs(3.8, output_type='ndarray')
    s = np.zeros(len(x))
    if len(pairs):
        ia, ib = pairs[:, 0], pairs[:, 1]
        d = np.linalg.norm(x[ia] - x[ib], axis=1)
        m = (d >= 2.4) & (d <= 3.8) & polar[ia] & polar[ib] & (
            (don[ia] & acc[ib]) | (acc[ia] & don[ib]))
        ia2, ib2, d2 = ia[m], ib[m], d[m]
        w = np.exp(-((d2 - 3.0) / 0.8) ** 2)
        np.add.at(s, ia2, w); np.add.at(s, ib2, w)
    s = np.minimum(s, 1.0)
    # positive inter-chain H-bond term with wrapping
    np_tree = cKDTree(x[nonpolar])
    pos = 0.0
    if len(pairs):
        ia, ib = pairs[:, 0], pairs[:, 1]
        d = np.linalg.norm(x[ia] - x[ib], axis=1)
        inter = (ia < nB_at) != (ib < nB_at)
        m = (d >= 2.4) & (d <= 3.8) & inter & polar[ia] & polar[ib] & (
            (don[ia] & acc[ib]) | (acc[ia] & don[ib]))
        if np.any(m):
            ia2, ib2, d2 = ia[m], ib[m], d[m]
            mids = 0.5 * (x[ia2] + x[ib2])
            nc = np_tree.query_ball_point(mids, 6.5, return_length=True)
            wwrap = 1.0 / (1.0 + np.exp(-(np.asarray(nc, float) - 12.0) / 4.0))
            # binder/target residue pair
            rb = np.where(ia2 < nB_at, aux['resB'][np.minimum(ia2, nB_at - 1)],
                          aux['resB'][np.minimum(ib2, nB_at - 1)])
            rt = np.where(ia2 >= nB_at,
                          aux['resT'][np.clip(ia2 - nB_at, 0, nT_at - 1)],
                          aux['resT'][np.clip(ib2 - nB_at, 0, nT_at - 1)])
            pv = p_var_matrix[rb, rt]
            pos = float(np.sum(pv * np.exp(-((d2 - 3.0) / 0.8) ** 2) * wwrap))
    # negative unsatisfied polar term
    neg = 0.0
    if np.any(polar):
        xp = x[polar]
        nc = np_tree.query_ball_point(xp, 6.5, return_length=True)
        wwrap = 1.0 / (1.0 + np.exp(-(np.asarray(nc, float) - 12.0) / 4.0))
        gamma = np.ones(len(x))
        for i in np.where(polar)[0]:
            rn = names[int(res[i])].upper().replace('MSE', 'MET')
            if rn in GAMMA2_RES and abs(qa[i]) > 0:
                gamma[i] = 2.0
        neg = float(np.sum(tilde[polar] * wwrap * (1.0 - s[polar]) * gamma[polar]))
        denom = math.sqrt(float(np.sum(tilde[polar] * wwrap)) + 1.0)
    else:
        denom = 1.0
    return (pos - neg) / (denom + 1e-12), dict(pos=pos, neg=neg, denom=denom,
                                              n_polar=int(polar.sum()), n_pairs=int(len(pairs)))


def compute_rem(p, rec, p0df, p0_uniform=True):
    nB, nT = p.nB, p.nT
    pae = np.asarray(p.pae, float)
    pld = np.asarray(p.plddt[:nB], float)
    pae_bt = pae[:nB, nB:]
    sym = 0.5 * (pae_bt + pae[nB:, :nB].T)
    # module 1: intra-binder PAE directional r_i
    Eintra = pae[:nB, :nB]
    d0 = v6.calc_d0(np.asarray([nB], float))[0]
    r_raw = np.mean(1.0 / (1.0 + (Eintra / max(d0, 1e-8)) ** 2), axis=1)
    Eintra_sym = 0.5 * (Eintra + Eintra.T)
    r_sym = np.mean(1.0 / (1.0 + (Eintra_sym / max(d0, 1e-8)) ** 2), axis=1)
    cbB = np.vstack([c.cb for c in p.binder]).astype(float)
    cbT = np.vstack([c.cb for c in p.target]).astype(float)
    d = np.linalg.norm(cbB[:, None, :] - cbT[None, :, :], axis=2)
    c_meso = (1.0 / (1.0 + np.exp((d - 8.0) / 1.0))).astype(float)
    p_var = (np.sqrt(np.maximum(pld[:, None] * r_raw[:, None], 0.0)) /
             (1.0 + (sym / 8.0) ** 2)).astype(float)
    pv_sym = (np.sqrt(np.maximum(pld[:, None] * r_sym[:, None], 0.0)) /
              (1.0 + (sym / 8.0) ** 2)).astype(float)
    qmat = p_var * c_meso
    w = qmat.sum(axis=1)
    S_pre = float(np.sum(w * r_raw) / (np.sum(w) + 1e-8))
    S_pre_sym = float(np.sum(w * r_sym) / (np.sum(w) + 1e-8)) if np.sum(w) > 0 else 0.0
    rec = rec or {}
    S_hot = rec.get('S_hot', None)
    S_harm = rec.get('S_harm', None)
    S_spec = rec.get('S_spec', None)
    if S_hot is None or S_harm is None or S_spec is None or not (
        np.isfinite(float(S_hot)) and np.isfinite(float(S_harm)) and np.isfinite(float(S_spec))
    ):
        s_bt, s_tb, e_hot, sigma = _ip.interface_features(pae, nB, nT)
        S_harm_calc = float(2.0 * s_bt * s_tb / (s_bt + s_tb + 1e-8))
        S_hot_calc = float(1.0 / (1.0 + (e_hot / 3.0) ** 2))
        S_spec_calc = float(sigma / (sigma + 6.0))
        if S_hot is None or not np.isfinite(float(S_hot)):
            S_hot = S_hot_calc
        if S_harm is None or not np.isfinite(float(S_harm)):
            S_harm = S_harm_calc
        if S_spec is None or not np.isfinite(float(S_spec)):
            S_spec = S_spec_calc
    S_hot, S_harm, S_spec = float(S_hot), float(S_harm), float(S_spec)
    S_loc = float((np.log(max(S_hot, 0.0) + EPS) + np.log(max(S_harm, 0.0) + EPS) +
                   np.log(max(S_spec, 0.0) + EPS) + np.log(max(S_pre, 0.0) + EPS)) / 4.0)
    S_loc_sym = float((np.log(max(S_hot, 0.0) + EPS) + np.log(max(S_harm, 0.0) + EPS) +
                       np.log(max(S_spec, 0.0) + EPS) + np.log(max(S_pre_sym, 0.0) + EPS)) / 4.0)
    # module 2: REM chemistry
    C_all = _res_cu(AA_ORDER)
    C_b = _res_cu([c for c in aux_names(p, 'binder')])
    C_t = _res_cu(aux_names(p, 'target'))
    # target six-channel features
    Y = C_t
    fcut = np.where(d <= 12.0, 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip(d - 12.0, 0.0, 3.0) / 3.0)))
    mask = (d >= 3.0) & (d <= 15.0)
    h = np.zeros((nB, 6), float)
    for (ca, cb), (ww, lam) in W_TRAP_VAR.items():
        K = p_var * fcut * ww * np.exp(-(d * d + 4.0) / (lam * lam)) * Y[:, cb][None, :]
        K = np.where(mask, K, 0.0)
        h[:, ca] += K.sum(axis=1)
    p0, Qall, Q0, VQ0 = p0_arrays(p0df)
    e_mat = h @ C_all.T
    mu = e_mat @ p0
    var = np.clip((e_mat * e_mat) @ p0 - mu * mu, 0.0, None)
    actual_e = np.sum(h * C_b, axis=1)
    z_rem = float(np.sum(actual_e - mu) / (math.sqrt(float(np.sum(var)) + 1e-6)))
    if p0_uniform:
        pu = np.full(len(AA_ORDER), 1.0 / len(AA_ORDER))
        Q0u = float(pu @ Qall); VQu = float(pu @ ((Qall - Q0u) ** 2))
        muu = e_mat @ pu; varu = np.clip((e_mat * e_mat) @ pu - muu * muu, 0.0, None)
        z_rem_u = float(np.sum(actual_e - muu) / (math.sqrt(float(np.sum(varu)) + 1e-6)))
    # module 3: REM Debye electrostatics
    Qb = _res_q(aux_names(p, 'binder')); Qt = _res_q(aux_names(p, 'target'))
    emask = (d >= 3.0) & (d <= 15.0)
    dt = np.where(emask, d, 1.0)
    psi = np.sum(p_var * (-Qt[None, :]) * np.exp(-dt / 8.0) / np.sqrt(dt * dt + 4.0) * emask,
                 axis=1)
    z_elec = float(np.sum((Qb - Q0) * psi) /
                   (math.sqrt(max(VQ0 * float(np.sum(psi * psi)), 0.0)) + 1e-6))
    if p0_uniform:
        z_elec_u = float(np.sum((Qb - Q0u) * psi) /
                         (math.sqrt(max(VQu * float(np.sum(psi * psi)), 0.0)) + 1e-6))
    # module 4
    aux = _atom_arrays(p)
    z_dew, dew_info = _z_dewet(p, p_var, qmat, aux)
    g = lambda z: 2.0 * np.arcsinh(z / 2.0)
    zbar = float((g(z_rem) + g(z_elec) + g(z_dew)) / 3.0)
    n_bb_val = rec.get('n_bb', None)
    if n_bb_val is None or not np.isfinite(float(n_bb_val)):
        caB = np.vstack([c.ca for c in p.binder]).astype(float)
        caT = np.vstack([c.ca for c in p.target]).astype(float)
        n_bb = float(cKDTree(caB).count_neighbors(cKDTree(caT), 2.8))
    else:
        n_bb = float(n_bb_val)
    S = float(S_loc + ALPHA * zbar - BETA_CLASH * math.tanh(n_bb / 2.0))
    S_sym = float(S_loc_sym + ALPHA * zbar - BETA_CLASH * math.tanh(n_bb / 2.0))
    S_u = float(S_loc + ALPHA * float((g(z_rem_u) + g(z_elec_u) + g(z_dew)) / 3.0) -
                BETA_CLASH * math.tanh(n_bb / 2.0)) if p0_uniform else np.nan
    return dict(S_pre=S_pre, S_pre_sym=S_pre_sym, S_loc=S_loc, S_loc_sym=S_loc_sym,
                S_hot=S_hot, S_harm=S_harm, S_spec=S_spec,
                r_intra_mean=float(np.mean(r_raw)), r_intra_sym_mean=float(np.mean(r_sym)),
                w_sum=float(np.sum(w)), pvar_sum=float(np.sum(p_var)), sum_c=float(np.sum(c_meso)),
                z_REM=z_rem, z_elec=z_elec, z_dewet=z_dew, z_chem_mean=zbar,
                S_STILL_REM=S, S_STILL_REM_uniform=S_u, S_STILL_REM_sym=S_sym,
                z_REM_uniform=z_rem_u if p0_uniform else np.nan,
                z_elec_uniform=z_elec_u if p0_uniform else np.nan,
                n_bb=n_bb, nB=nB, nT=nT,
                dew_pos=dew_info['pos'], dew_neg=dew_info['neg'], dew_denom=dew_info['denom'],
                dew_n_polar=dew_info['n_polar'], dew_n_pairs=dew_info['n_pairs'])


def aux_names(p, which):
    if which == 'binder':
        return [r for c in p.binder for r in c.resnames]
    return [r for c in p.target for r in c.resnames]


def parse_and_score(rec, p0df, p0_uniform=True):
    p = v6.parse_complex(rec, {}, mode=str(rec.get('mode', 'static')))
    out = compute_rem(p, rec, p0df, p0_uniform=p0_uniform)
    out.update(mapping_ok=bool(p.mapping_ok), pae_mode=p.pae_mode,
               pae_changed=bool(p.pae_changed))
    return out
