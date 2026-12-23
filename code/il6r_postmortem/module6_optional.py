# -*- coding: utf-8 -*-
"""Module 6: generate optional GPU scripts + budget only (do not execute GPU work)."""
import os, json
from pathlib import Path
import pandas as pd

EXP = Path(r"D:\dsh\downloads\paper3_supplement_experiments\exp5_il6r_postmortem")
RES = EXP / "results"
OPT = EXP / "optional_gpu"
YAML_DIR = OPT / "focus_inputs_yaml"
FASTA_DIR = OPT / "focus_fasta"
for d in [OPT, YAML_DIR, FASTA_DIR]:
    d.mkdir(parents=True, exist_ok=True)
COFOLD = Path(r"D:\dsh\downloads\IL6R_cofold_2026-12-19")
man = pd.read_csv(COFOLD / "manifest.csv", encoding="utf-8-sig")
M = pd.read_csv(RES / "il6r_96_master_table.csv", encoding="utf-8-sig")
M = M.merge(man[["job_id", "target_sequence", "target_msa_path", "target_msa_sha256"]], on="job_id", how="left")
focus = M[(pd.to_numeric(M["ipTM"], errors="coerce") >= 0.75) |
          ((M["batch"] == "batch2") & (M["expressed_bool"] == True))].copy()
focus["reason_iptm_ge_075"] = pd.to_numeric(focus["ipTM"], errors="coerce") >= 0.75
focus["reason_batch2_expressed"] = (focus["batch"] == "batch2") & (focus["expressed_bool"] == True)
focus["selection_reason"] = focus.apply(
    lambda r: "+".join([x for x, ok in [("iPTM>=0.75", r["reason_iptm_ge_075"]),
                                        ("Batch2_expressed", r["reason_batch2_expressed"])] if ok]),
    axis=1)
focus_cols = ["job_id", "batch", "binder_class", "sequence", "length", "ipTM", "kd_status",
              "expressed_bool", "reason_iptm_ge_075", "reason_batch2_expressed", "selection_reason",
              "target_sequence", "target_msa_path", "target_msa_sha256"]
focus[focus_cols].to_csv(OPT / "focus_subset.csv", index=False)
focus[["job_id", "ipTM", "selection_reason"]].to_csv(OPT / "focus_job_ids.csv", index=False)

for r in focus.itertuples(index=False):
    job = r.job_id
    yml = (
        "version: 1\n"
        "sequences:\n"
        "- protein:\n"
        "    id: A\n"
        f"    sequence: {r.sequence}\n"
        "    msa: empty\n"
        "- protein:\n"
        "    id: B\n"
        f"    sequence: {r.target_sequence}\n"
        f"    msa: {r.target_msa_path}\n"
    )
    (YAML_DIR / f"{job}.yaml").write_text(yml, encoding="utf-8")
    fasta = (">protein|name=binder_A\n" + r.sequence + "\n>protein|name=IL6R_B\n" +
             r.target_sequence + "\n")
    (FASTA_DIR / f"{job}.fasta").write_text(fasta, encoding="utf-8")

n = len(focus)
per_job_s = 36.4 * 60 / 96.0  # measured 96-job wall time / 96 on RTX 4080 SUPER 32GB
boltz_min_per_seed = (n * per_job_s + 90) / 60.0
boltz_total_min = boltz_min_per_seed * 4
chai_per_job_s = 84.0  # public single-sequence Chai-1 A40 benchmark (small complex)
chai_total_min = n * chai_per_job_s / 60.0

boltz_script = f"""#!/bin/bash
# Optional: Boltz-2 seeds 1-4 on the focus subset (35 candidates).
# Do not run while the GPU instance is shut down. Upload this optional_gpu/ folder to
# /root/autodl-tmp/il6r_cofold/optional_gpu first; the existing IL6R MSA must remain at
# /root/autodl-tmp/il6r_cofold/target_msa/09ad119720bc08c655b23a554e0ec888e39363d49687886f95ed857839371254.a3m
set -euo pipefail
BASE="${{BASE:-/root/autodl-tmp/il6r_cofold}}"
source "$BASE/venv2/bin/activate"
cd "$BASE/optional_gpu"
test -d focus_inputs_yaml || {{ echo "missing focus_inputs_yaml"; exit 1; }}
test -f "$BASE/cache/boltz2_conf.ckpt" || {{ echo "missing Boltz-2 cache"; exit 1; }}
for seed in 1 2 3 4; do
  out="boltz2_seed_${{seed}}"
  if [ -f "$out/boltz.log" ] && grep -q "Number of failed examples: 0" "$out/boltz.log"; then
    echo "[seed $seed] already complete, skip"
    continue
  fi
  rm -rf "$out"; mkdir -p "$out"
  echo "[seed $seed] start $(date)"
  boltz predict focus_inputs_yaml --model boltz2 --cache "$BASE/cache" --out_dir "$out" \\
    --accelerator gpu --devices 1 --diffusion_samples 1 --recycling_steps 3 \\
    --sampling_steps 200 --seed "$seed" --write_full_pae --no_kernels \\
    --preprocessing-threads 8 --num_workers 2 > "$out/boltz.log" 2>&1
  echo "[seed $seed] done $(date)"
done
echo "ALL SEEDS DONE"
"""
(OPT / "run_boltz2_seeds1to4.sh").write_text(boltz_script, encoding="utf-8")

chai_py = '''# -*- coding: utf-8 -*-
"""Run Chai-1 (one diffusion sample) over focus FASTA files with full output export."""
import os, sys, json
from pathlib import Path
import numpy as np
from chai_lab.chai1 import run_inference

fasta_dir = Path(sys.argv[1])
out_root = Path(sys.argv[2])
out_root.mkdir(parents=True, exist_ok=True)
use_msa_server = os.environ.get("CHAI_USE_MSA_SERVER", "0") == "1"
rows = []
for fasta in sorted(fasta_dir.glob("*.fasta")):
    job = fasta.stem
    out = out_root / job
    if (out / "done.json").exists():
        print("skip", job, flush=True)
        continue
    if out.exists():
        import shutil
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    candidates = run_inference(
        fasta_file=fasta, output_dir=out,
        use_esm_embeddings=True, use_msa_server=use_msa_server,
        num_trunk_recycles=3, num_diffn_timesteps=200,
        num_diffn_samples=1, seed=0, device="cuda:0",
    )
    cif_paths = [str(p) for p in candidates.cif_paths]
    cfgs = list(out.glob("scores.model_idx_*.npz"))
    pae_saved = plddt_saved = False
    if cfgs:
        z = np.load(cfgs[0])
        for k in z.files:
            kl = k.lower()
            if "pae" in kl:
                np.save(out / "pae.npy", z[k]); pae_saved = True
            if "plddt" in kl:
                np.save(out / "plddt.npy", z[k]); plddt_saved = True
        np.savez(out / "scores_copy.npz", **{k: z[k] for k in z.files})
    (out / "done.json").write_text(json.dumps({
        "job_id": job, "cif_paths": cif_paths,
        "score_npz": [str(p) for p in cfgs],
        "pae_npy_saved": pae_saved, "plddt_npy_saved": plddt_saved,
        "use_msa_server": use_msa_server,
    }, indent=2), encoding="utf-8")
    print("done", job, flush=True)
print("CHAI DONE", flush=True)
'''
(OPT / "run_chai1_spotlight.py").write_text(chai_py, encoding="utf-8")

chai_sh = f"""#!/bin/bash
# Optional: Chai-1 single-sample spotlight on the focus subset (35 candidates).
# Default is Chai-1 single-sequence mode; set CHAI_USE_MSA_SERVER=1 to use its MSA server.
set -euo pipefail
BASE="${{BASE:-/root/autodl-tmp/il6r_cofold}}"
PY="${{PYTHON_BIN:-$BASE/venv2/bin/python}}"
"$PY" -c "import chai_lab" 2>/dev/null || {{ echo "chai_lab missing: pip install chai_lab==0.6.1"; exit 1; }}
cd "$BASE/optional_gpu"
CHAI_USE_MSA_SERVER="${{CHAI_USE_MSA_SERVER:-0}}" "$PY" run_chai1_spotlight.py focus_fasta chai1_spotlight
echo "CHAI1 SPOTLIGHT DONE"
"""
(OPT / "run_chai1_spotlight.sh").write_text(chai_sh, encoding="utf-8")

readme = f"""# Optional GPU spotlight runs (NOT submitted)

Focus subset: **{n} candidates** = all iPTM >= 0.75 (24) + all 14 Batch2 expressed,
deduplicated (3 overlap). See `focus_subset.csv`, `focus_job_ids.csv`.

## Timing / cost estimate (RTX 4080 SUPER 32GB, measured on this project)

- Boltz-2 measured: 96 complexes in 36.43 min = **{per_job_s:.2f} s/complex**.
- Focus {n} x 4 seeds: about **{boltz_min_per_seed:.1f} min per seed**, **{boltz_total_min:.0f} min total**
  plus model-load overhead per seed.
- Chai-1 single-sequence public benchmark: ~84 s/complex on A40 (small complex);
  {n} x 84 s = **~{chai_total_min:.0f} min** on one GPU; consumer 4080S may be similar or slower.
- GPU-hours: Boltz 4-seed ~**{boltz_total_min/60:.1f} h**, Chai-1 ~**{chai_total_min/60:.1f} h**.
- At the public AutoDL vGPU-32G rate of ~**1.58 CNY/h** (2026 market report), estimated
  ~**{boltz_total_min/60*1.58:.1f} CNY** for Boltz seeds 1-4 and
  ~**{chai_total_min/60*1.58:.1f} CNY** for Chai-1. Confirm the actual rate in your console.

## Files

- `focus_inputs_yaml/`: {n} Boltz-2 YAMLs, A=binder, B=IL6R, binder `msa: empty`,
  target uses the existing IL6R MSA path `/root/autodl-tmp/il6r_cofold/target_msa/09ad119720bc08c655b23a554e0ec888e39363d49687886f95ed857839371254.a3m`.
- `focus_fasta/`: {n} Chai-1 two-chain FASTA files (`protein|name=binder_A`, `protein|name=IL6R_B`).
- `run_boltz2_seeds1to4.sh`: run seeds 1-4 sequentially, reusing the existing Boltz venv/cache.
- `run_chai1_spotlight.sh` + `run_chai1_spotlight.py`: Chai-1 single-sample run, exports CIF
  plus PAE/pLDDT extracted from `scores.model_idx_0.npz` when present.
- `focus_subset.csv` / `focus_job_ids.csv`.

## Upload & run (only after you decide to pay for GPU)

```bash
# from local Windows (adjust host/port)
scp -P 23101 -r optional_gpu root@connect.weste.seetacloud.com:/root/autodl-tmp/il6r_cofold/
ssh -p 23101 root@connect.weste.seetacloud.com
cd /root/autodl-tmp/il6r_cofold/optional_gpu
bash run_boltz2_seeds1to4.sh
# Chai-1 (install first if needed)
python -m venv --system-site-packages ../chai_venv
../chai_venv/bin/pip install "chai_lab==0.6.1"
PYTHON_BIN=../chai_venv/bin/python bash run_chai1_spotlight.sh
```

**Do not run** these while the instance is stopped. No GPU task was submitted by this project.
"""
(OPT / "README.md").write_text(readme, encoding="utf-8")
print("focus n", n, "boltz_min_per_seed", round(boltz_min_per_seed, 1), "boltz_total_min", round(boltz_total_min, 1), "chai_min", round(chai_total_min, 1))
print("wrote", OPT)
