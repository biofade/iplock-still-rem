# -*- coding: utf-8 -*-
"""Analyze the optional Boltz-2 seeds 1-4 outputs with the frozen STILL/ipLock pipeline.

Run after the GPU outputs are downloaded and extracted to:
  D:\\dsh\\downloads\\IL6R_gpu_optional_2026-12-19\\optional_gpu\\boltz2_seed_<seed>\\boltz_results_focus_inputs_yaml\\predictions\\<job>
"""
import os
for _k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_k, "1")
import sys, json, math, time
from pathlib import Path
import numpy as np
import pandas as pd
from multiprocessing import Pool

DEPS = r"D:\dsh\cache\tmp\il6r_postmortem_deps"
sys.path.insert(0, DEPS)
sys.path.insert(0, r"D:\dsh\work\still_v7")
sys.path.insert(0, r"D:\dsh\downloads\STILL_V6\code")
sys.path.insert(0, r"D:\dsh\downloads\STILL_REM\code")
sys.path.insert(0, r"D:\dsh\downloads\STILL_HEAD_EXACT\code")

COFOLD = Path(r"D:\dsh\downloads\IL6R_cofold_2026-12-19")
EXP = Path(r"D:\dsh\downloads\paper3_supplement_experiments\exp5_il6r_postmortem")
GPU = Path(r"D:\dsh\downloads\IL6R_gpu_optional_2026-12-19")
FOCUS = pd.read_csv(EXP / "optional_gpu" / "focus_subset.csv", encoding="utf-8-sig")
P0 = Path(r"D:\dsh\downloads\paper3_supplement_experiments\exp1_still_rem_final\results\p0_independent_surface.csv")
OUT = GPU / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
_P0 = None


def init_worker():
    global _P0
    from still_rem_core import load_p0
    _P0 = load_p0(P0)


def worker(args):
    job, seed = args
    import still_v7_core as v7, still_v6_core as v6, v9_features as v9, still_v7_mfeatures as mf
    from still_rem_core import parse_and_score
    row = FOCUS[FOCUS["job_id"] == job].iloc[0]
    d = GPU / "optional_gpu" / f"boltz2_seed_{seed}" / "boltz_results_focus_inputs_yaml" / "predictions" / job
    rec = {
        "uid": f"{job}_seed{seed}", "design_id": job, "job_id": job, "mode": "static",
        "cif": str(d / f"{job}_model_0.cif"), "pae": str(d / f"pae_{job}_model_0.npz"),
        "pae_format": "npz", "plddt_path": str(d / f"plddt_{job}_model_0.npz"),
        "confidence_path": str(d / f"confidence_{job}_model_0.json"),
        "binder_seq": row["sequence"], "target_seq": row["target_sequence"],
    }
    try:
        p7 = v7.parse_complex(rec, {}, mode="static")
        b = v7.compute_gap_v7(p7)
        c = v9.compute_extras(p7)
        prep = mf.prepare_core(p7)
        sv = np.linalg.svd(1.0 / (1.0 + (prep["sym"] / 8.0) ** 2), compute_uv=False)
        m1a8 = float(sv[0]) if len(sv) else 0.0
        S_bt = float(b["S_bt"]); S_tb = float(b["S_tb"])
        S_harm = 2.0 * S_bt * S_tb / (S_bt + S_tb + 1e-8)
        S_hot = 1.0 / (1.0 + (float(c["E_hot_depth"]) / 3.0) ** 2)
        S_spec = m1a8 / (m1a8 + 6.0)
        ipLock = (math.log(S_harm + 0.05) + math.log(S_hot + 0.05) + math.log(S_spec + 0.05)) / 3.0
        n_bb = float(b.get("n_bb", np.nan))
        rec_rem = dict(rec)
        rec_rem.update(S_bt=S_bt, S_tb=S_tb, S_harm=S_harm, S_hot=S_hot, S_spec=S_spec,
                       Psi0=ipLock, n_bb=n_bb, E_hot_depth=float(c["E_hot_depth"]))
        p6 = v6.parse_complex(rec, {}, mode="static")
        rem = parse_and_score(rec_rem, _P0, p0_uniform=False)
        conf = json.loads(Path(rec["confidence_path"]).read_text())
        pair = conf.get("pair_chains_iptm", {})
        b2t = (pair.get("0", {}) or {}).get("1")
        t2b = (pair.get("1", {}) or {}).get("0")
        return dict(job_id=job, seed=seed, ok=True,
                    S_bt=S_bt, S_tb=S_tb, S_harm=S_harm, S_hot=S_hot, S_spec=S_spec,
                    ipLock=ipLock, S_STILL_REM=rem.get("S_STILL_REM"), S_pre=rem.get("S_pre"),
                    z_REM=rem.get("z_REM"), z_elec=rem.get("z_elec"), z_dewet=rem.get("z_dewet"),
                    n_bb=n_bb, ipTM=conf.get("iptm"), ptm=conf.get("ptm"),
                    complex_plddt=conf.get("complex_plddt"),
                    binder_to_target_iptm=b2t, target_to_binder_iptm=t2b,
                    iptm_asym=(b2t - t2b) if (b2t is not None and t2b is not None) else np.nan,
                    error="")
    except Exception as e:
        return dict(job_id=job, seed=seed, ok=False, error=f"{type(e).__name__}: {e}")


def main():
    seeds = [1, 2, 3, 4]
    jobs = FOCUS["job_id"].tolist()
    tasks = [(j, s) for s in seeds for j in jobs]
    print("tasks", len(tasks), flush=True)
    rows = []
    t0 = time.time()
    with Pool(4, initializer=init_worker) as pool:
        for i, o in enumerate(pool.imap_unordered(worker, tasks, chunksize=2), 1):
            rows.append(o)
            if i % 20 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} elapsed {time.time()-t0:.1f}s", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "gpu_boltz_seed_metrics_seeds1to4.csv", index=False)
    print("errors", int((~D.ok.astype(bool)).sum()))
    # add seed 0 from master
    M = pd.read_csv(EXP / "il6r_96_master_table.csv", encoding="utf-8-sig")
    S0 = M[M["job_id"].isin(jobs)].copy()
    S0["seed"] = 0
    keep = ["job_id", "seed", "ipTM", "ipLock", "S_STILL_REM", "S_hot", "S_harm", "S_spec",
            "S_pre", "z_REM", "z_elec", "z_dewet", "complex_plddt"]
    S0 = S0[keep].copy()
    newcols = ["job_id", "seed", "ipTM", "ipLock", "S_STILL_REM", "S_hot", "S_harm", "S_spec",
               "S_pre", "z_REM", "z_elec", "z_dewet", "complex_plddt"]
    Snew = D[D["ok"] == True][newcols].copy() if "ok" in D else D[newcols].copy()
    All = pd.concat([S0, Snew], ignore_index=True)
    All.to_csv(OUT / "gpu_boltz_seed_metrics_seeds0to4.csv", index=False)
    # stability summary
    rows = []
    for job, g in All.groupby("job_id"):
        r = {"job_id": job}
        for metric in ["ipTM", "ipLock", "S_STILL_REM"]:
            v = pd.to_numeric(g[metric], errors="coerce").dropna().to_numpy(float)
            r[metric + "_mean"] = float(np.mean(v))
            r[metric + "_std"] = float(np.std(v, ddof=1)) if len(v) > 1 else np.nan
            r[metric + "_min"] = float(np.min(v))
            r[metric + "_max"] = float(np.max(v))
            r[metric + "_seed0"] = float(pd.to_numeric(g[g.seed == 0][metric], errors="coerce").iloc[0])
        rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "gpu_seed_stability_summary.csv", index=False)
    # rank stability (seed 0 vs 1-4) by ipTM / ipLock / S_STILL_REM
    from scipy.stats import spearmanr
    rr = []
    for metric in ["ipTM", "ipLock", "S_STILL_REM"]:
        piv = All.pivot_table(index="job_id", columns="seed", values=metric, aggfunc="mean")
        for seed in [1, 2, 3, 4]:
            common = piv[[0, seed]].dropna()
            rho = float(spearmanr(common[0], common[seed]).correlation) if len(common) >= 3 else np.nan
            rr.append(dict(metric=metric, seed=seed, n=len(common), spearman_vs_seed0=rho))
    pd.DataFrame(rr).to_csv(OUT / "gpu_seed_rank_spearman.csv", index=False)
    print(S.sort_values("ipTM_mean", ascending=False).head(10).to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
