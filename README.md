# ipLock & STILL-REM

Pure-NumPy `ipLock`, self-contained NumPy/SciPy `STILL-REM`, benchmark evaluation pipelines, and figure-generation code for **Variational free-energy triage and analytical random-energy physics for zero-fit protein binder screening** (`v1.0.0`).

The complete benchmark archive (16,520 scored complexes, 5,350 matched 0.5 Å perturbations, 6,160 five-seed diffusion runs, 1,232 Chai-1 seed-0 runs, 96-candidate IL-6R post-mortem tables, and 600-DPI/vector figures) is hosted on Zenodo at [10.5281/zenodo.25555725](https://doi.org/10.5281/zenodo.25555725).

## Contents

- `code/` — pure-NumPy `ipLock` (`iplock_minimal.py`), self-contained `STILL-REM` (`iplock_pkg/still_rem_core.py`), baseline evaluation scripts, STILL v1/v2 utilities, and benchmark evaluation code.
- `code/il6r_postmortem/` — IL-6R post-mortem analysis and SPR-workbook provenance scripts.
- `figure_scripts/` — scripts generating Figures 1–6 and Supplementary Figures S1–S7.
- `docs/QUICKSTART.md` — self-contained quickstart for the reference scores.
- `requirements.txt` — Python dependencies.
- `CITATION.cff` — citation metadata.
- `LICENSE` — MIT license for code.

## Quick Start

```bash
python -m pip install -r requirements.txt
python code/quickstart.py
```

The quickstart evaluates a bundled example case without hardcoded paths.

## Reproducibility Notes

- The exact STILL v1/v2 score builder referenced in internal development reports is not included; the frozen STILL score tables in the Zenodo archive support all reported metrics.
- Empirical-Bayes standardization reproduces all 5,820 external rows and 44 of 46 development target groups; 181 of 10,700 development rows (AN:Cas9 and CAO:SARS_CoV2_RBD) differ and are documented in the data archive.
- Six active auxiliary CSVs retain legacy exact-string unseen blocks tagged `_LEGACY_EXACT_STRING`, which are excluded from reported metrics.

## Licenses & Citation

- **Code:** MIT License
- **Benchmark data, tables, figure source data, and figures (Zenodo):** CC BY 4.0
- Please cite the associated article and the Zenodo archive ([10.5281/zenodo.25555725](https://doi.org/10.5281/zenodo.25555725)).
