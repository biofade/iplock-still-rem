"""One-command ipLock + STILL-REM demo for the bundled case01 complex.

Run from any directory:
    python code/quickstart.py

The demo reads the bundled CIF + PAE NPZ, computes the ipLock PAE descriptors,
and runs the self-contained analytical STILL-REM implementation with the
bundled independent SCOPe 2.08 prior.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
sys.path.insert(0, str(CODE))

from iplock_pkg import still_v6_core as v6
from iplock_pkg import iplock_minimal as ip
from iplock_pkg import still_rem_core as sr


def main() -> None:
    cif = ROOT / "examples" / "case01_scorpion_Cn2" / "case01_scorpion_Cn2.cif"
    pae_path = ROOT / "examples" / "case01_scorpion_Cn2" / "case01_scorpion_Cn2_pae.npz"
    if not cif.exists() or not pae_path.exists():
        raise FileNotFoundError("Bundled case01 CIF/PAE is missing")

    chains = v6.read_protein_chains(cif)
    if len(chains) < 2:
        raise ValueError("Demo structure must contain binder and target chains")
    binder, target = chains[0], chains[1]
    n_binder, n_target = binder.n_res, target.n_res

    pae = np.asarray(np.load(pae_path)["pae"], dtype=float)
    t0 = time.perf_counter()
    s_bt, s_tb, e_hot, sigma = ip.interface_features(pae, n_binder, n_target)
    s_harm = 2.0 * s_bt * s_tb / (s_bt + s_tb + 1e-8)
    s_hot = 1.0 / (1.0 + (e_hot / 3.0) ** 2)
    s_spec = sigma / (sigma + 6.0)
    ip_lock = ip.ipLock(pae, n_binder, n_target)
    t_ip = time.perf_counter() - t0

    rec = {
        "design_id": "case01_scorpion_Cn2",
        "cif": str(cif),
        "pae": str(pae_path),
        "pae_format": "npz",
        "binder_seq": binder.seq,
        "target_seq": target.seq,
        "mode": "static",
    }
    t1 = time.perf_counter()
    p0 = sr.load_p0()
    rem = sr.parse_and_score(rec, p0)
    t_rem = time.perf_counter() - t1

    print("Case: case01_scorpion_Cn2")
    print(f"Chains: binder={binder.id}({n_binder} aa), target={target.id}({n_target} aa)")
    print(f"S_bt={s_bt:.4f} S_tb={s_tb:.4f} S_harm={s_harm:.4f} S_hot={s_hot:.4f} S_spec={s_spec:.4f}")
    print(f"ipLock = {ip_lock:.6f}  ({1000*t_ip:.2f} ms)")
    print(f"STILL_REM = {rem['S_STILL_REM']:.6f}  ({1000*t_rem:.1f} ms)")
    if "S_STILL_REM_uniform" in rem and np.isfinite(rem["S_STILL_REM_uniform"]):
        print(f"STILL_REM_uniform = {rem['S_STILL_REM_uniform']:.6f}")
    print("Demo completed without any absolute-path dependency.")


if __name__ == "__main__":
    main()
