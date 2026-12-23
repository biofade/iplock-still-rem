# Archival Baseline Evaluation Code (`code/baselines/`)

This directory contains the archival per-complex baseline computation and tie-aware evaluation scripts used to generate the frozen 14-baseline benchmark tables (`02_benchmark_16520/`).

## Note on `still_v7_core.py` and `u_koff` vs. `u_koff_smooth`
- `baselines_core.py` imports `still_v7_core.py` (copied into this directory from the original development environment so imports resolve locally without hardcoded absolute paths).
- `still_v7_core.py` implements the smooth hydrogen-bond wrapping descriptor `u_koff_smooth` (`w_HB = exp(-((r - 3.0) / 1.4)^2) * f_cut48(r)` with smooth sigmoid nonpolar wrapping `n_c`) documented in Supplementary Note 2, whereas the earlier `code/still_v1/still_v6_core.py` contains the pre-smoothing `u_koff` (`0.8 Å` Gaussian width on `[2.4, 3.8] Å` with hard `6.5 Å` ball count).
- For production single-complex `ipLock` and `STILL-REM` scoring, use the self-contained `code/iplock_pkg/` (`iplock_minimal.py` and `still_rem_core.py`) and `code/quickstart.py`.
