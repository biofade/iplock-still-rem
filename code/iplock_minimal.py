"""Minimal pure-NumPy ipLock reference implementation.

Given a predicted aligned error (PAE) matrix and the binder/target chain
lengths, computes the three interface descriptors and the zero-fit score.
No label-fitted coefficients are used.
"""

import numpy as np

EPS = 0.05
K_HOT = 16
TAU_HOT = 1.5
HOT_SCALE = 3.0
SPEC_SCALE = 8.0
SPEC_HALF = 6.0
PAE_CUTOFF = 10.0


def _d0(n):
    n = np.asarray(n, dtype=float)
    return np.maximum(1.0, 1.24 * (np.maximum(n, 16.0) - 15.0) ** (1.0 / 3.0) - 1.8)


def _direction_row_scores(pae_dir, cutoff=PAE_CUTOFF):
    valid = pae_dir < cutoff
    n = valid.sum(axis=1)
    d0 = _d0(n)
    ptm = 1.0 / (1.0 + (pae_dir / d0[:, None]) ** 2)
    return np.where(valid, ptm, 0.0).sum(axis=1) / np.maximum(n, 1)


def interface_features(pae, n_binder, n_target):
    """Return S_bt, S_tb, E_hot and sigma1 for one complex."""
    pae = np.asarray(pae, dtype=float)
    n_binder = int(n_binder)
    n_target = int(n_target)
    if pae.shape != (n_binder + n_target, n_binder + n_target):
        raise ValueError("PAE shape does not match binder + target lengths")

    pae_bt = pae[:n_binder, n_binder:]
    pae_tb = pae[n_binder:, :n_binder]
    sym = 0.5 * (pae_bt + pae_tb.T)

    s_bt = float(_direction_row_scores(pae_bt).max()) if pae_bt.size else 0.0
    s_tb = float(_direction_row_scores(pae_tb).max()) if pae_tb.size else 0.0

    if sym.size:
        k = min(K_HOT, sym.size)
        smallest = np.partition(sym.ravel(), k - 1)[:k]
        # Boltzmann soft-minimum depth (positive; log-sum-exp form)
        e_hot = float(-TAU_HOT * np.log(np.mean(np.exp(-smallest / TAU_HOT))))
    else:
        e_hot = 0.0

    if sym.size:
        w = 1.0 / (1.0 + (sym / SPEC_SCALE) ** 2)
        sigma1 = float(np.linalg.svd(w, compute_uv=False)[0])
    else:
        sigma1 = 0.0

    return s_bt, s_tb, e_hot, sigma1


def ipLock_from_features(s_bt, s_tb, e_hot, sigma1, eps=EPS):
    s_harm = 2.0 * s_bt * s_tb / (s_bt + s_tb + 1e-8)
    s_hot = 1.0 / (1.0 + (e_hot / HOT_SCALE) ** 2)
    s_spec = sigma1 / (sigma1 + SPEC_HALF)
    return float(
        (np.log(s_harm + eps) + np.log(s_hot + eps) + np.log(s_spec + eps)) / 3.0
    )


def ipLock(pae, n_binder, n_target, eps=EPS):
    """Compute ipLock for one complex directly from its PAE matrix."""
    return ipLock_from_features(*interface_features(pae, n_binder, n_target), eps=eps)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    pae = rng.gamma(shape=2.0, scale=5.0, size=(120, 120))
    print(ipLock(pae, 40, 80))
