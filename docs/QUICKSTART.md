# Quickstart

## 1. Run the single-complex `ipLock` + `STILL-REM` demo
```bash
python 02_原始数据/code/quickstart.py
```
Expected verified output on `case01_scorpion_Cn2`:
- `ipLock = -0.003003`
- `STILL_REM = -0.024537`
- `STILL_REM_uniform = -0.043033`

All localization features (`S_hot`, `S_harm`, `S_spec`) and cross-chain Cα–Cα backbone clashes (`n_bb`) are computed automatically from the input CIF and PAE NPZ with zero hardcoded paths.

## 2. Re-render any publication figure (portable relative paths)
```bash
python 01_图片与绘图脚本/Paper3_ipLock_Figures/scripts/plot_figure1.py
python 01_图片与绘图脚本/Paper3_ipLock_Figures/scripts/plot_figure2.py
python 01_图片与绘图脚本/Paper3_ipLock_Figures/scripts/plot_figure3.py
python 01_图片与绘图脚本/Paper3_ipLock_Figures/scripts/plot_figure4.py
python 01_图片与绘图脚本/Paper3_ipLock_Figures/scripts/plot_figure5.py
python 01_图片与绘图脚本/Paper3_ipLock_Figures/scripts/plot_figure6.py
python 01_图片与绘图脚本/make_si_figs.py
python 01_图片与绘图脚本/plot_si_figs_S5_S7.py
```
Main Figures 1–6 are generated only by the formal entry under `01_图片与绘图脚本/Paper3_ipLock_Figures/`. The same-named outer scripts are retained read-only in `01_图片与绘图脚本/legacy_scripts_archived/` for provenance and are not part of the formal pipeline.

## 3. Verify SHA-256 data integrity
Run from the project root (`Paper3_ipLock/`):
```bash
sha256sum -c 02_原始数据/manifest/SHA256SUMS.txt
```
