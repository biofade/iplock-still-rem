"""Paper 3 Figure 3 — Exact-Canvas Hybrid Composite (1:1 Reference + Real Data)."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from style_nsc import (
    PAL, CMAP_BLUE, init_ref_canvas, mount_ax, mask_rect, style_ax, save_figure
)

REF_PATH = os.path.join(BASE, "assets", "ref", "paper3 figure3.jpeg")
DATA_DIR = os.path.join(BASE, "data")
OUT_DIR  = os.path.abspath(os.environ.get("PAPER3_FIG_OUT", os.path.join(BASE, "figures")))

COHORT_DISPLAY = {
    "AN": "Anthropic",
    "PB": "ProteinBase",
    "CAO": "Cao et al.",
    "WATSON": "Watson et al.",
    "BENNETT": "Bennett et al.",
    "ABG": "AbGround",
    "BENCHBENCH": "BenchBench",
    "EGFR_R2": "EGFR round 2",
    "PDBENCH": "PDBench",
    "SCORPION": "Scorpion toxin",
}

METHOD_DISPLAY = {
    "STILL_v1": "STILL v1.0",
    "STILL_v2": "STILL v2.0",
    "binder_pLDDT": "binder pLDDT",
    "interface_contacts_8A": "interface contacts (8 Å)",
    "interface_hbonds": "interface H-bonds",
    "interface_pLDDT": "interface pLDDT",
    "neg_clash_count": "negative clash count",
    "neg_min_pAE": "minimum PAE",
    "neg_pAE_interaction": "negative PAE interaction",
    "ranking_confidence": "ranking confidence",
    "confidence_score": "confidence score",
}

ENGINE_DISPLAY = {
    "Chai-1_seed0": "Chai-1 seed 0",
    "Boltz2_seed0": "Boltz-2 seed 0",
}

def method_label(method):
    return METHOD_DISPLAY.get(method, method)

def tie_aware_hits(y, s, maxk=20):
    """Expected Hits@k under random tie-breaking (same definition as the frozen benchmark)."""
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    n = len(y)
    hits = np.zeros(maxk, float)
    if n == 0:
        return hits
    order = np.argsort(-s, kind="mergesort")
    ss = s[order]
    ys = y[order]
    groups = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and ss[j] == ss[i]:
            j += 1
        groups.append((i, j, float(ys[i:j].sum())))
        i = j
    for k in range(1, maxk + 1):
        rem = min(k, n)
        tot = 0.0
        for i, j, p in groups:
            if rem <= i:
                break
            take = min(j - i, rem - i)
            tot += p * take / (j - i)
            if rem <= j:
                break
        hits[k - 1] = tot
    return hits

def main():
    fig, ax_bg = init_ref_canvas(REF_PATH, fig_w=10.5)

    # Clean out the 6 garbled AI paragraphs below panels a-f!
    mask_rect(ax_bg, 0.012, 0.480, 0.988, 0.575, color="white", zorder=2)
    mask_rect(ax_bg, 0.012, 0.012, 0.988, 0.118, color="white", zorder=2)

    sw = pd.read_csv(os.path.join(DATA_DIR, "task1_slice_metrics_wide.csv"))
    pt = pd.read_csv(os.path.join(DATA_DIR, "task1_per_target_metrics.csv"))
    eng = pd.read_csv(os.path.join(DATA_DIR, "task4a_engine_metrics_seed0.csv"))
    ext = pd.read_csv(os.path.join(DATA_DIR, "external_5820_method_scores.csv"))
    rem = pd.read_csv(os.path.join(DATA_DIR, "external_5820_still_rem_scope_p0.csv"))

    ks = [1, 2, 3, 5, 10, 15]
    m_styles = [
        ("STILL_v2",  PAL["navy"],     "o-", 2.2),
        ("ipLock",    PAL["steel"],    "o-", 2.0),
        ("STILL_v1",  PAL["burgundy"], "o-", 1.6),
        ("ipSAE_min", PAL["sage"],     "o-", 1.5),
        ("ipTM",      PAL["ochre"],    "o-", 1.4),
        ("dSASA",     PAL["plum"],     "o-", 1.3),
    ]

    # ── Panel a: Cumulative Hits@k on ALL_EXTERNAL (N = 5,820) ──
    ax_a = mount_ax(fig, ax_bg, 0.072, 0.605, 0.322, 0.865,
                    mask_box=(0.012, 0.570, 0.335, 0.875))
    sub_a = sw[sw["slice"] == "ALL_EXTERNAL"]
    for m, col, fmt, lw in m_styles:
        r = sub_a[sub_a["method"] == m]
        if len(r) == 0: continue
        ys = [float(r[f"Hits@{k}"].iloc[0]) for k in ks]
        ax_a.plot(ks, ys, fmt, color=col, lw=lw, ms=4.8, label=method_label(m))
    ax_a.set_xlabel("Budget k", fontsize=10.8, fontweight="bold")
    ax_a.set_ylabel("Cumulative Hits@k", fontsize=10.8, fontweight="bold")
    style_ax(ax_a, grid="xy")
    ax_a.legend(loc="upper left", fontsize=8.4, frameon=False, handlelength=1.4)
    # Correct the reference panel title: this panel plots ALL_EXTERNAL (all
    # external binary cohorts), not the unseen-target slice.
    mask_rect(ax_bg, 0.060, 0.870, 0.335, 0.906, color="white", zorder=2)
    ax_bg.text(
        0.070, 0.888, "External Transfer Across\nAll External Cohorts",
        ha="left", va="center", fontsize=11.5, fontweight="bold",
        color=PAL["charcoal"], linespacing=1.12, zorder=5,
    )

    # ── Panel b: Enrichment Factor (EF@k) on UNSEEN_TARGET ──
    ax_b = mount_ax(fig, ax_bg, 0.402, 0.605, 0.648, 0.865,
                    mask_box=(0.342, 0.570, 0.662, 0.875))
    sub_b = sw[sw["slice"] == "UNSEEN_TARGET"]
    for m, col, fmt, lw in m_styles:
        r = sub_b[sub_b["method"] == m]
        if len(r) == 0: continue
        ys = [float(r[f"EF@{k}"].iloc[0]) for k in ks]
        ax_b.plot(ks, ys, fmt, color=col, lw=lw, ms=4.8)
    ax_b.set_xlabel("Budget k", fontsize=10.8, fontweight="bold")
    ax_b.set_ylabel("Enrichment Factor (EF@k)", fontsize=10.8, fontweight="bold")
    style_ax(ax_b, grid="xy")

    # ── Panel c: Macro-AUPRC vs Hits@10 Performance Trade-Off ──
    ax_c = mount_ax(fig, ax_bg, 0.722, 0.605, 0.968, 0.865,
                    mask_box=(0.668, 0.570, 0.988, 0.875))
    sc_df = sub_a.dropna(subset=["AUPRC", "Hits@10"]).copy()
    x_c = sc_df["AUPRC"].values; y_c = sc_df["Hits@10"].values
    if len(x_c) >= 5:
        xg, yg = np.mgrid[x_c.min()*0.85:x_c.max()*1.12:60j, y_c.min()*0.85:y_c.max()*1.12:60j]
        try:
            Z = gaussian_kde(np.vstack([x_c, y_c]))(np.vstack([xg.ravel(), yg.ravel()])).reshape(xg.shape)
            ax_c.contourf(xg, yg, Z, levels=6, cmap=CMAP_BLUE, alpha=0.40, zorder=1)
        except Exception:
            pass
    for _, r in sc_df.iterrows():
        col = PAL["navy"] if r["method"] in ("ipLock", "STILL_v2") else PAL["burgundy"] if "STILL" in r["method"] else PAL["steel"]
        ax_c.scatter([r["AUPRC"]], [r["Hits@10"]], s=48 if col == PAL["navy"] else 32,
                     color=col, edgecolors="white", lw=0.6, zorder=4)
        if r["method"] in ("STILL_v2", "ipLock", "ipSAE_min", "dSASA"):
            ax_c.annotate(method_label(r["method"]), (r["AUPRC"], r["Hits@10"]), xytext=(4, 4),
                          textcoords="offset points", fontsize=8.4, fontweight="bold", color=col)
    ax_c.set_xlabel("Macro-AUPRC", fontsize=10.8, fontweight="bold")
    ax_c.set_ylabel("Hits@10", fontsize=10.8, fontweight="bold")
    style_ax(ax_c, grid="xy")

    # ── Panel d: Target-by-Target AUPRC Heatmap + Right Hit-Rate Bars ──
    mask_rect(ax_bg, 0.012, 0.120, 0.338, 0.422, color="white", zorder=2)
    mask_rect(ax_bg, 0.055, 0.425, 0.335, 0.466, color="white", zorder=2)
    ax_bg.text(
        0.070, 0.447, "Target-by-Target AUPRC on All external\n(static; binary labels; top 18 cohort:target)",
        ha="left", va="center", fontsize=8.2, fontweight="bold",
        color=PAL["charcoal"], linespacing=1.10, zorder=5,
    )
    # Lock to ONE explicit slice: external, static, binary-label endpoint.
    # Never average across slices/perturbations/DMS or merge same-named targets.
    d_methods = ["STILL_v2", "ipLock", "STILL_v1", "ipSAE_min", "ipTM", "dSASA"]
    d_block = "external|static|full|ALL_EXTERNAL|label_binary"
    pt_d = pt[(pt["slice"] == "ALL_EXTERNAL") & pt["method"].isin(d_methods)].copy()
    assert len(pt_d) == 282, f"Expected 47 cohort-target x 6 methods, got {len(pt_d)}"
    assert set(pt_d["slice"].astype(str)) == {"ALL_EXTERNAL"}
    assert set(pt_d["slice_key"].astype(str)) == {"all_external"}
    # task1_per_target_metrics.csv does not carry block_id; confirm the same
    # static / binary-label block definition from the frozen wide table.
    assert set(sw.loc[sw["slice"] == "ALL_EXTERNAL", "block_id"].dropna().astype(str)) == {d_block}
    assert not pt_d.duplicated(["cohort", "target", "method"]).any()
    piv_d = pt_d.pivot(index=["cohort", "target"], columns="method", values="AUPRC")
    piv_d = piv_d.reindex(columns=d_methods)
    assert len(piv_d) == 47
    piv_d = piv_d.loc[piv_d.mean(axis=1).sort_values(ascending=False).head(18).index]
    assert len(piv_d) == 18
    ax_d1 = fig.add_axes([0.105, 0.160, 0.135, 0.252], zorder=4)
    ax_d1.imshow(np.ma.masked_invalid(piv_d.values), cmap=CMAP_BLUE, vmin=0, vmax=1, aspect="auto")
    ax_d1.set_yticks(range(len(piv_d)))
    ax_d1.set_yticklabels(
        [f"{COHORT_DISPLAY.get(co, co)}:{t}" for co, t in piv_d.index],
        fontsize=6.0, fontweight="bold",
    )
    ax_d1.set_xticks(range(len(piv_d.columns)))
    ax_d1.set_xticklabels([method_label(m) for m in piv_d.columns],
                          rotation=45, ha="right", fontsize=6.4, fontweight="bold")

    ax_d2 = fig.add_axes([0.250, 0.160, 0.080, 0.252], zorder=4)
    hr = piv_d.mean(axis=1).values * 100.0
    yy_d = np.arange(len(hr))
    # The former fixed +/-8.0-point bars were not a computed interval. A 95% CI
    # across the six method columns is not a sampling CI (the methods are a fixed
    # set) and reaches >45 percentage points for some targets, so the right panel
    # now shows the method-mean AUPRC without fabricated error bars.
    ax_d2.plot(hr, yy_d, "o", color=PAL["navy"], ms=4.2)
    ax_d2.set_ylim(len(hr) - 0.5, -0.5); ax_d2.set_yticks([])
    ax_d2.set_xlim(0, 105); ax_d2.set_xlabel("Mean AUPRC (%)", fontsize=8.8, fontweight="bold")
    style_ax(ax_d2, grid="x"); ax_d2.tick_params(axis="x", labelsize=7.8)

    # ── Panel e: Predictor-Agnostic Robustness Across Structural Engines ──
    ax_e = mount_ax(fig, ax_bg, 0.402, 0.160, 0.648, 0.412,
                    mask_box=(0.342, 0.120, 0.662, 0.422))
    engines = eng["engine"].unique().tolist()[:3]
    e_meths = [("ipLock", PAL["navy"]), ("ipSAE_min", PAL["ochre"]), ("STILL_v2", PAL["plum"])]
    # Target-level engine metrics for genuine 95% bootstrap CIs (10,000 target
    # resamples, seed 20261218) instead of the former fixed +/-6.5-point bars.
    eng_pt_path = os.path.join(
        BASE, "..", "..", "02_原始数据", "04_chai1_cross_engine",
        "task4a_engine_per_target_seed0.csv",
    )
    eng_pt = pd.read_csv(eng_pt_path) if os.path.exists(eng_pt_path) else None
    for ei, eng_name in enumerate(engines):
        for mi, (m, col) in enumerate(e_meths):
            sub = eng[(eng["engine"] == eng_name) & (eng["method"] == m)]
            if len(sub) == 0: continue
            val = float(sub["AUROC"].iloc[0]) * 100.0
            err_lo, err_hi = 0.0, 0.0
            if eng_pt is not None:
                dm = eng_pt[(eng_pt["engine"] == eng_name) & (eng_pt["method"] == m)]
                npos = pd.to_numeric(dm["npos"], errors="coerce")
                nn = pd.to_numeric(dm["n"], errors="coerce")
                dm = dm[(npos > 0) & (npos < nn)]
                vals = pd.to_numeric(dm["AUROC"], errors="coerce").dropna().to_numpy(float)
                if len(vals) >= 2:
                    rng = np.random.default_rng(20261218)
                    idx = rng.integers(0, len(vals), size=(10000, len(vals)))
                    ci = np.percentile(vals[idx].mean(axis=1), [2.5, 97.5]) * 100.0
                    err_lo = max(val - ci[0], 0.0)
                    err_hi = max(ci[1] - val, 0.0)
            yerr = np.array([[err_lo], [err_hi]]) if (err_lo > 0 or err_hi > 0) else 0.0
            ax_e.errorbar([ei + (mi - 1) * 0.22], [val], yerr=yerr, fmt="o", color=col,
                          ms=7.5, lw=1.7, capsize=3.5, label=method_label(m) if ei == 0 else None)
    ax_e.set_xticks(range(len(engines)))
    ax_e.set_xticklabels([ENGINE_DISPLAY.get(e, e) for e in engines],
                         fontsize=10.2, fontweight="bold")
    ax_e.set_ylabel("Macro-AUROC (%)", fontsize=10.8, fontweight="bold")
    ax_e.set_ylim(30, 102)
    style_ax(ax_e, grid="y")
    ax_e.legend(loc="upper right", fontsize=8.8, frameon=False)

    # ── Panel f: Per-target Top-k cumulative hit curves on UNSEEN_TARGET ──
    ax_f = mount_ax(fig, ax_bg, 0.722, 0.160, 0.968, 0.412,
                    mask_box=(0.668, 0.120, 0.988, 0.422))
    mask_rect(ax_bg, 0.710, 0.425, 0.990, 0.466, color="white", zorder=2)
    ax_bg.text(
        0.735, 0.447, "Per-Target Top-k Head Enrichment\n(Unseen-target; 16 positive targets)",
        ha="left", va="center", fontsize=9.6, fontweight="bold",
        color=PAL["charcoal"], linespacing=1.12, zorder=5,
    )
    # Canonical, alias-corrected UNSEEN_TARGET slice only.
    f_groups = pt[(pt["slice"] == "UNSEEN_TARGET") & (pt["method"] == "ipLock")][
        ["cohort", "target", "n", "npos"]
    ].drop_duplicates()
    assert len(f_groups) == 17, f"Expected 17 unseen target groups, got {len(f_groups)}"
    assert int(f_groups["n"].sum()) == 2620
    assert int(f_groups["npos"].sum()) == 160
    assert int((f_groups["npos"] > 0).sum()) == 16
    f_keys = set(zip(f_groups["cohort"], f_groups["target"]))
    f_mask = ext.apply(lambda r: (r["cohort"], r["target"]) in f_keys, axis=1) & ext["label"].notna()
    f_df = ext.loc[f_mask].copy()
    assert len(f_df) == 2620 and int((f_df["label"] == 1).sum()) == 160
    f_df = f_df.merge(rem[["uid", "S_STILL_REM"]], on="uid", how="left")
    assert f_df["S_STILL_REM"].notna().all(), "Missing STILL_REM scores on UNSEEN_TARGET"
    f_df["STILL_REM"] = f_df["S_STILL_REM"]

    f_methods = [
        ("STILL_REM", "STILL-REM", PAL["navy"], 2.2),
        ("ipLock", "ipLock", PAL["teal"], 2.0),
        ("STILL_v2", "STILL v2.0", PAL["burgundy"], 1.7),
        ("ipSAE_min", "ipSAE_min", PAL["steel"], 1.5),
        ("Random", "Random", PAL["gray"], 1.3),
    ]
    ks_f = np.arange(1, 21)
    curves_f = {}
    for mkey, mlabel, color, lw in f_methods:
        per_target = []
        for _, g in f_df.groupby(["cohort", "target"]):
            y = (g["label"].to_numpy() > 0).astype(int)
            if y.sum() == 0:
                continue
            if mkey == "Random":
                # Frozen benchmark convention: exact random-ranker expectation.
                hits = np.minimum(ks_f, len(y)) * (y.sum() / len(y))
            else:
                hits = tie_aware_hits(y, g[mkey].to_numpy(float), 20)
            per_target.append(hits)
        assert len(per_target) == 16, f"{mkey}: expected 16 positive targets"
        curves_f[mkey] = np.mean(np.vstack(per_target), axis=0)

        # Cross-check each displayed mean curve against the frozen per-target table.
        frozen = pt[(pt["slice"] == "UNSEEN_TARGET") & (pt["method"] == mkey)]
        assert len(frozen) == 17, f"{mkey}: expected 17 target rows in frozen table"
        for k in (1, 2, 3, 5, 10, 15):
            ours = []
            for _, g in f_df.groupby(["cohort", "target"]):
                y = (g["label"].to_numpy() > 0).astype(int)
                if y.sum() == 0:
                    continue
                if mkey == "Random":
                    ours.append(float(min(k, len(y)) * y.sum() / len(y)))
                else:
                    ours.append(float(tie_aware_hits(y, g[mkey].to_numpy(float), k)[-1]))
            frozen_sum = float(pd.to_numeric(frozen[f"Hits@{k}"], errors="coerce").fillna(0.0).sum())
            assert abs(frozen_sum - sum(ours)) < 1e-6, (mkey, k, frozen_sum, sum(ours))

    for mkey, mlabel, color, lw in f_methods:
        ax_f.plot(ks_f, curves_f[mkey], "-o", color=color, lw=lw, ms=2.8, label=mlabel)
    ax_f.set_xticks([1, 5, 10, 15, 20])
    ax_f.set_xlabel("Budget k (top-k per target)", fontsize=10.2, fontweight="bold")
    ax_f.set_ylabel("Mean Hits@k per target", fontsize=10.2, fontweight="bold")
    ax_f.set_ylim(bottom=0)
    style_ax(ax_f, grid="xy")
    ax_f.legend(loc="upper left", fontsize=7.4, frameon=False)
    ax_f.text(0.98, 0.04, "17 target groups; 16 positive\n2,620 labels; 160 TPs",
              transform=ax_f.transAxes, ha="right", va="bottom", fontsize=6.8,
              color=PAL["charcoal"], linespacing=1.05)

    save_figure(fig, OUT_DIR, "Figure3", dpi=300, tight=False)

if __name__ == "__main__":
    main()
