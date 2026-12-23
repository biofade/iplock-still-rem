# -*- coding: utf-8 -*-
"""Re-score the 5,820 Boltz-2 external benchmark complexes with STILL-REM under
the independent SCOPe p0 (and uniform p0) for a like-for-like reference.

This mirrors STILL_REM/code/run_extract.py exactly except for the p0 path.
"""
import os
for _k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_k, "1")
import sys, time, math
from pathlib import Path
import numpy as np, pandas as pd
from multiprocessing import Pool

DEPS = r"D:\dsh\cache\tmp\il6r_postmortem_deps"
sys.path.insert(0, DEPS)
sys.path.insert(0, r"D:\dsh\work\still_v7")
sys.path.insert(0, r"D:\dsh\downloads\STILL_V6\code")
sys.path.insert(0, r"D:\dsh\downloads\STILL_REM\code")

WORK = Path(r"D:\dsh\work\paper_bundle")
OUT = Path(r"D:\dsh\downloads\paper3_supplement_experiments\exp5_il6r_postmortem")
RES = OUT / "results"
P0_INDEP = Path(r"D:\dsh\downloads\paper3_supplement_experiments\exp1_still_rem_final\results\p0_independent_surface.csv")
_P0 = None


def _init():
    global _P0
    from still_rem_core import load_p0
    _P0 = load_p0(P0_INDEP)


def _prep(rec):
    r = dict(rec)
    for k in ["plddt_path", "confidence_path", "binder_seq", "target_seq", "pae_format"]:
        v = r.get(k)
        if v is None or (isinstance(v, float) and math.isnan(v)) or str(v) in ("nan", "None", ""):
            r[k] = None if k != "pae_format" else "npz"
    return r


def _score(rec):
    from still_rem_core import parse_and_score
    try:
        r = _prep(rec)
        o = parse_and_score(r, _P0, p0_uniform=True)
        out = {k: rec.get(k) for k in ["uid", "design_id", "cohort", "target", "mode", "score_set",
                                       "subset", "pool", "label", "label_high100", "label_an_10nM",
                                       "label_cao_sc50_10nM", "in_std1043", "kd_nM"]}
        out.update(o)
        out["ok"] = True
        out["error"] = ""
    except Exception as e:
        out = {k: rec.get(k) for k in ["uid", "design_id", "cohort", "target", "mode", "score_set",
                                       "subset", "pool", "label", "label_high100", "label_an_10nM",
                                       "label_cao_sc50_10nM", "in_std1043", "kd_nM"]}
        out["ok"] = False
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def main():
    F = pd.read_pickle(WORK / "base_scores.pkl")
    F = F[F["subset"] == "external"].copy()
    F["_row"] = np.arange(len(F))
    recs = F.to_dict("records")
    print("external rows", len(recs), flush=True)
    t0 = time.time()
    rows = []
    with Pool(8, initializer=_init, maxtasksperchild=20) as pool:
        for i, o in enumerate(pool.imap_unordered(_score, recs, chunksize=4), 1):
            rows.append(o)
            if i % 100 == 0 or i == len(recs):
                print(f"{i}/{len(recs)} elapsed={time.time()-t0:.1f}s", flush=True)
    df = pd.DataFrame(rows)
    meta = F[["uid", "_row"]]
    df = df.merge(meta, on="uid", how="left").sort_values("_row").drop(columns=["_row"])
    outpath = RES / "external_5820_still_rem_scope_p0.csv"
    df.to_csv(outpath, index=False)
    print("wrote", outpath, df.shape, "errors", int((~df["ok"].astype(bool)).sum()),
          "elapsed", round(time.time()-t0, 1), flush=True)


if __name__ == "__main__":
    main()
