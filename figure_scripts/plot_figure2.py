"""Paper 3 Figure 2 — Exact-Canvas Hybrid Composite (1:1 Reference + Real Data)."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from style_nsc import (
    PAL, CMAP_WARM, init_ref_canvas, mount_ax, mask_rect, style_ax, save_figure
)

REF_PATH = os.path.join(BASE, "assets", "ref", "paper3 figure2.jpeg")
DATA_DIR = os.path.join(BASE, "data")
OUT_DIR  = os.path.abspath(os.environ.get("PAPER3_FIG_OUT", os.path.join(BASE, "figures")))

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

TARGET_DISPLAY = {
    "SARS_CoV2_RBD": "SARS-CoV-2 RBD",
    "SARS_CoV": "SARS-CoV",
}

def method_label(method):
    return METHOD_DISPLAY.get(method, method)

def pooled_pr_ap(y_true, scores):
    """Exact pooled step-AP (sklearn average_precision_score) with ties merged."""
    mask = np.isfinite(y_true) & np.isfinite(scores)
    y = (y_true[mask] > 0).astype(int)
    s = scores[mask]
    if len(y) == 0 or y.sum() == 0:
        raise ValueError("Pooled PR endpoint has no positive labels")
    return float(average_precision_score(y, s)), precision_recall_curve(y, s)

def target_level_ap(df, label_col, score_col):
    """Macro-AP = mean of per-target average_precision_score values.

    Only target groups with at least one positive and one negative labelled
    record contribute, matching the macro-AUPRC target population.
    """
    vals = []
    for _, g in df[[label_col, score_col, "target"]].dropna().groupby("target"):
        y = (g[label_col].values > 0).astype(int)
        if y.sum() == 0 or y.sum() == len(y):
            continue
        vals.append(float(average_precision_score(y, g[score_col].values)))
    if not vals:
        raise ValueError("No mixed target groups for macro-AP")
    return float(np.mean(vals)), len(vals)

def main():
    fig, ax_bg = init_ref_canvas(REF_PATH, fig_w=10.5)
    # Remove the stray reference-canvas panel letter at the far right edge.
    mask_rect(ax_bg, 0.984, 0.327, 0.997, 0.337, color="white", zorder=2)

    sw = pd.read_csv(os.path.join(DATA_DIR, "task1_slice_metrics_wide.csv"))
    pt = pd.read_csv(os.path.join(DATA_DIR, "per_target_metrics_ipLock_plus_14baselines.csv"))
    ci = pd.read_csv(os.path.join(DATA_DIR, "macro_metric_confidence_intervals.csv"))
    rob = pd.read_csv(os.path.join(DATA_DIR, "scale_law_4a_robustness_per_target.csv"))
    dev = pd.read_csv(os.path.join(DATA_DIR, "dev_static_5350_method_scores.csv"))

    dev_sw = sw[sw["slice"] == "Dev ALL5"].copy()
    ks = [1, 2, 3, 5, 10, 15]
    methods_ab = [
        ("ipLock",          PAL["navy"],     "*-", 2.4, 8.5),
        ("neg_min_pAE",     PAL["teal"],     "o-", 1.7, 5.5),
        ("ipSAE_max",       PAL["burgundy"], "o-", 1.6, 5.0),
        ("ipSAE_min",       PAL["steel"],    "o-", 1.6, 5.0),
        ("interface_pLDDT", PAL["plum"],     "o-", 1.4, 4.5),
        ("pDockQ2",         PAL["ochre"],    "o-", 1.4, 4.5),
        ("dSASA",           PAL["sage"],     "o-", 1.4, 4.5),
        ("Random",          PAL["gray"],     "o-", 1.3, 4.0),
    ]

    # ── Panel a: Cumulative Head Enrichment Trajectories (k = 1 to 15) ──
    ax_a = mount_ax(fig, ax_bg, 0.055, 0.682, 0.488, 0.908,
                    mask_box=(0.000, 0.648, 0.495, 0.916))
    for m, col, fmt, lw, ms in methods_ab:
        sub = dev_sw[dev_sw["method"] == m]
        if len(sub) == 0: continue
        ys = [float(sub[f"Hits@{k}"].iloc[0]) for k in ks]
        ax_a.plot(ks, ys, fmt, color=col, lw=lw, ms=ms, label=method_label(m), zorder=5 if m == "ipLock" else 3)
        if m == "ipLock":
            ax_a.annotate(f"ipLock\nHits@10 = {int(round(ys[4]))}", (10, ys[4]),
                          xytext=(10.4, ys[4] - 32), fontsize=9.8, fontweight="bold", color=PAL["navy"],
                          arrowprops=dict(arrowstyle="->", color=PAL["navy"], lw=1.2))
    ax_a.set_xticks(ks)
    ax_a.set_xlabel("Budget k (top-k per target)", fontsize=11.0, fontweight="bold")
    ax_a.set_ylabel("Cumulative Hits@k", fontsize=11.0, fontweight="bold")
    style_ax(ax_a, grid="xy")
    ax_a.legend(loc="upper left", fontsize=8.8, frameon=False, handlelength=1.6)

    # ── Panel b: Enrichment Factor Trajectories (EF@k) ──
    ax_b = mount_ax(fig, ax_bg, 0.558, 0.682, 0.968, 0.908,
                    mask_box=(0.505, 0.648, 0.988, 0.916))
    for m, col, fmt, lw, ms in methods_ab:
        sub = dev_sw[dev_sw["method"] == m]
        if len(sub) == 0: continue
        ys = [float(sub[f"EF@{k}"].iloc[0]) for k in ks]
        ax_b.plot(ks, ys, fmt, color=col, lw=lw, ms=ms, zorder=5 if m == "ipLock" else 3)
        if m == "ipLock":
            ax_b.annotate(f"ipLock\nEF@10 = {ys[4]:.2f}", (10, ys[4]),
                          xytext=(10.0, ys[4] + 0.55), fontsize=9.8, fontweight="bold", color=PAL["navy"],
                          ha="center", arrowprops=dict(arrowstyle="->", color=PAL["navy"], lw=1.2))
    ax_b.set_xticks(ks)
    ax_b.set_xlabel("Budget k (top-k per target)", fontsize=11.0, fontweight="bold")
    ax_b.set_ylabel("Enrichment Factor (EF)", fontsize=11.0, fontweight="bold")
    style_ax(ax_b, grid="xy")

    # ── Panel c: Per-Target AUPRC Heatmap (45 Targets × 15 Methods) + Lollipops ──
    # Extend the clean mask over the old reference cohort headers, which
    # otherwise remain as clipped text fragments above the heatmap.
    mask_rect(ax_bg, 0.012, 0.305, 0.988, 0.620, color="white", zorder=2)
    pt_dev = pt[(pt["mode"] == "static") & (pt["group"] == "ALL5")].copy() if "mode" in pt.columns else pt.copy()
    # The per-target table also carries the legacy 1,043-design standard pool;
    # the heatmap and AUPRC strip are the full 45-target development slice.
    pt_dev = pt_dev[pt_dev["subset"].astype(str) == "full"].copy()
    if len(pt_dev) == 0:
        pt_dev = pt.copy()
    # Use the 45 positive (cohort, target) groups.  Pivoting on target alone
    # merged same-named targets from different cohorts and dropped five groups.
    pt_dev = pt_dev[pd.to_numeric(pt_dev["npos"], errors="coerce") > 0].copy()
    pt_dev["target_key"] = pt_dev["cohort"].astype(str) + "|" + pt_dev["target"].astype(str)
    cohort_order = ["AN", "PB", "CAO", "WATSON", "BENNETT"]
    pt_dev["_crank"] = pt_dev["cohort"].map({c: i for i, c in enumerate(cohort_order)})
    order = (
        pt_dev[["_crank", "cohort", "target", "target_key"]]
        .drop_duplicates("target_key")
        .sort_values(["_crank", "target"])
        .reset_index(drop=True)
    )
    keys = order["target_key"].tolist()
    piv = pt_dev.pivot_table(index="method", columns="target_key", values="AUPRC", aggfunc="mean")
    piv = piv.reindex(columns=keys)
    # Order the 14 baselines by mean AUPRC descending, then add ipLock as the
    # 15th method.  (The previous top-14-then-prepend logic left only 14 rows.)
    m_ord = [
        m for m in piv.mean(axis=1).sort_values(ascending=False).index
        if m != "ipLock"
    ][:14]
    m_ord = ["ipLock"] + m_ord
    piv = piv.loc[m_ord]

    ax_c = fig.add_axes([0.155, 0.392, 0.585, 0.195], zorder=4)
    im = ax_c.imshow(piv.values, cmap=CMAP_WARM, vmin=0.0, vmax=1.0, aspect="auto")
    ax_c.set_yticks(range(len(m_ord)))
    ax_c.set_yticklabels([method_label(m) for m in m_ord], fontsize=7.4, fontweight="bold")
    ax_c.get_yticklabels()[0].set_color(PAL["navy"])
    ax_c.set_xticks(range(piv.shape[1]))
    label_by_key = order.set_index("target_key")["target"].to_dict()
    ax_c.set_xticklabels([str(TARGET_DISPLAY.get(label_by_key[k], label_by_key[k]))[:8] for k in keys],
                         rotation=90, ha="center", va="top", fontsize=7.0, fontweight="bold")
    # The x-axis title was redundant with the panel title and collided with the
    # colorbar.  The panel title/caption retain the 45-target scope.
    ax_c.set_xlabel("")
    # Restore cohort grouping above the heatmap (data-derived spans and counts).
    bar_colors = {"AN": PAL["navy"], "PB": PAL["rose"], "CAO": PAL["ochre"],
                  "WATSON": PAL["sage"], "BENNETT": PAL["plum"]}
    cohort_display = {
        "AN": "Anthropic",
        "PB": "ProteinBase",
        "CAO": "Cao et al.",
        "WATSON": "Watson et al.",
        "BENNETT": "Bennett et al.",
    }
    n_cols = piv.shape[1]
    pos = 0
    for c in cohort_order:
        cnt = int((order["cohort"] == c).sum())
        if cnt == 0:
            continue
        xs = 0.155 + (pos / n_cols) * 0.585
        xe = 0.155 + ((pos + cnt) / n_cols) * 0.585
        ax_bg.add_patch(plt.Rectangle((xs, 0.590), xe - xs, 0.005,
                                      facecolor=bar_colors[c], edgecolor="none", zorder=3))
        cohort_name = cohort_display[c]
        if " et al." in cohort_name:
            first, rest = cohort_name.split(" ", 1)
            header = f"{first}\n{rest} ({cnt})"
        else:
            header = f"{cohort_name}\n({cnt})"
        ax_bg.text(0.5 * (xs + xe), 0.599, header, ha="center", va="bottom",
                   fontsize=6.0, fontweight="bold", color=PAL["charcoal"], zorder=5)
        pos += cnt

    # Remove the old reference colorbar label before drawing the new one.
    mask_rect(ax_bg, 0.300, 0.292, 0.660, 0.310, color="white", zorder=2)
    cax = fig.add_axes([0.320, 0.328, 0.340, 0.014], zorder=5)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Per-target AUPRC", fontsize=9.8, fontweight="bold")
    cb.ax.tick_params(labelsize=8.8)
    # Explicit legend for the real missing-score cells (ipTM and ranking_confidence
    # do not have predictor JSON for all targets) and for the selected labels.
    ax_bg.add_patch(plt.Rectangle((0.666, 0.338), 0.008, 0.008,
                                  facecolor="white", edgecolor=PAL["charcoal"], lw=0.6, zorder=5))
    ax_bg.text(0.677, 0.342, "white = no score/JSON", ha="left", va="center",
               fontsize=5.8, fontweight="bold", color=PAL["charcoal"], zorder=5)
    ax_bg.text(0.682, 0.314, "AUPRC strip: mean over available targets", ha="left", va="center",
               fontsize=5.2, fontweight="bold", color=PAL["charcoal"], zorder=5)

    # Right Hits@10 & AUPRC lollipops
    ax_c1 = fig.add_axes([0.758, 0.392, 0.095, 0.195], zorder=4)
    ax_c2 = fig.add_axes([0.868, 0.392, 0.098, 0.195], zorder=4)
    yy_c = np.arange(len(m_ord))
    hits_m = [float(dev_sw.loc[dev_sw["method"] == m, "Hits@10"].iloc[0]) if (dev_sw["method"] == m).any() else 0.0 for m in m_ord]
    auprc_m = [float(piv.loc[m].mean()) for m in m_ord]
    for i, (h, a) in enumerate(zip(hits_m, auprc_m)):
        col_i = PAL["navy"] if i == 0 else (PAL["teal"] if i < 3 else PAL["steel"])
        ax_c1.hlines(i, 0, h, color=col_i, lw=1.4); ax_c1.scatter([h], [i], s=26, color=col_i, zorder=4)
        ax_c1.text(h + 4, i, f"{int(round(h))}", va="center", fontsize=8.0, fontweight="bold", color=col_i)
        ax_c2.hlines(i, 0, a, color=col_i, lw=1.4); ax_c2.scatter([a], [i], s=26, color=col_i, zorder=4)
        ax_c2.text(a + 0.02, i, f"{a:.3f}", va="center", fontsize=8.0, fontweight="bold", color=col_i)
    for axi, xl, xm in [(ax_c1, "Hits@10", 205), (ax_c2, "AUPRC", 0.68)]:
        axi.set_ylim(len(m_ord) - 0.5, -0.5); axi.set_yticks([])
        axi.set_xlim(0, xm); axi.set_xlabel(xl, fontsize=9.5, fontweight="bold")
        style_ax(axi, grid="x")
        axi.tick_params(axis="x", labelsize=8.0)

    # ── Panel d: Macro-AUPRC & Macro-AUROC 95% Bootstrap CI ──
    mask_rect(ax_bg, 0.000, 0.012, 0.335, 0.258, color="white", zorder=2)
    ci_dev = ci[ci["slice"] == "Dev ALL5"].copy()
    m_ci = ci_dev[ci_dev["metric"] == "AUPRC"].sort_values("point", ascending=False).head(10)["method"].tolist()
    ax_d1 = fig.add_axes([0.112, 0.052, 0.098, 0.200], zorder=4)
    ax_d2 = fig.add_axes([0.225, 0.052, 0.098, 0.200], zorder=4)
    for axi, met, xl in [(ax_d1, "AUPRC", "Macro-AUPRC"), (ax_d2, "AUROC", "Macro-AUROC")]:
        sub_m = ci_dev[ci_dev["metric"] == met].set_index("method")
        for i, m in enumerate(m_ci):
            if m not in sub_m.index: continue
            r = sub_m.loc[m]
            pt_v = float(r["point"]); lo = float(r["ci_low"]); hi = float(r["ci_high"])
            col_i = PAL["navy"] if m == "ipLock" else PAL["steel"]
            axi.errorbar([pt_v], [i], xerr=[[max(0, pt_v - lo)], [max(0, hi - pt_v)]],
                         fmt="o", color=col_i, ms=4.8, lw=1.2, capsize=2.0)
        axi.set_ylim(len(m_ci) - 0.5, -0.5)
        axi.set_xlabel(xl, fontsize=9.2, fontweight="bold")
        style_ax(axi, grid="x")
        axi.tick_params(axis="x", labelsize=8.0)
    ax_d1.set_yticks(range(len(m_ci))); ax_d1.set_yticklabels([method_label(m) for m in m_ci], fontsize=5.4, fontweight="bold")
    ax_d2.set_yticks([])

    # ── Panel e: Perturbation Resilience (Static vs 0.5 Å Gaussian Noise) ──
    ax_e = mount_ax(fig, ax_bg, 0.382, 0.082, 0.652, 0.252,
                    mask_box=(0.338, 0.012, 0.662, 0.258))
    m_rob = [m for m in ["ipLock", "ipSAE_min", "STILL_v2", "STILL_v1", "ipSAE_max", "pDockQ2", "neg_min_pAE", "dSASA"]
             if m in rob["method"].unique()]
    v_rob = [rob.loc[rob["method"] == m, "spearman_static_4a"].dropna().values for m in m_rob]
    r_cols = [PAL["navy"], PAL["steel"], PAL["burgundy"], PAL["teal"], PAL["ochre"], PAL["sage"], PAL["plum"], PAL["gray"]]
    vp = ax_e.violinplot(v_rob, positions=range(len(m_rob)), widths=0.68, showmeans=False, showmedians=False, showextrema=False)
    for body, col in zip(vp["bodies"], r_cols):
        body.set_facecolor(col); body.set_edgecolor(PAL["charcoal"]); body.set_lw(0.7); body.set_alpha(0.65)
    for i, v in enumerate(v_rob):
        if len(v):
            ax_e.scatter([i], [np.median(v)], s=20, color="white", ec=PAL["charcoal"], lw=0.8, zorder=5)
    ax_e.axhline(0.95, color=PAL["navy"], ls="--", lw=1.0)
    ax_e.set_xticks(range(len(m_rob)))
    ax_e.set_xticklabels([method_label(m) for m in m_rob], rotation=42, ha="right", fontsize=8.0, fontweight="bold")
    ax_e.set_ylabel("Per-Target Spearman r", fontsize=9.8, fontweight="bold")
    ax_e.set_ylim(0.35, 1.03)
    style_ax(ax_e, grid="y")

    # ── Panel f: pooled PR (left) vs macro-AP (right) on the two high-affinity heads ──
    mask_rect(ax_bg, 0.668, 0.000, 0.988, 0.262, color="white", zorder=2)
    ax_f1 = fig.add_axes([0.700, 0.170, 0.132, 0.082], zorder=4)
    ax_f2 = fig.add_axes([0.700, 0.052, 0.132, 0.082], zorder=4)
    ax_f3 = fig.add_axes([0.900, 0.052, 0.084, 0.200], zorder=4)

    pr_methods = [
        ("ipLock",     PAL["navy"], 1.6),
        ("ipSAE_min",  PAL["steel"], 1.2),
        ("neg_min_pAE", PAL["teal"], 1.2),
        ("dSASA",      PAL["gray"], 1.1),
    ]
    endpoint_specs = [
        ("label_high100", "≤100 nM", ax_f1),
        ("label_cao_sc50_10nM", "≤10 nM", ax_f2),
    ]
    pooled_ap = {}
    for col, endpoint, ax in endpoint_specs:
        for m, color, lw in pr_methods:
            assert m in dev.columns, f"Missing score column {m}"
            sub = dev[[col, m]].dropna()
            ap, (prec, rec, _) = pooled_pr_ap(sub[col].values, sub[m].values)
            pooled_ap[(col, m)] = ap
            ax.step(rec, prec, where="post", color=color, lw=lw,
                    label=f"{method_label(m)} ({ap:.3f})")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_xlabel(f"Recall ({endpoint})", fontsize=8.2, fontweight="bold", labelpad=1)
        ax.set_ylabel("Precision", fontsize=8.2, fontweight="bold", labelpad=1)
        style_ax(ax, grid="xy"); ax.tick_params(labelsize=7.0)
    ap_ip100 = pooled_ap[("label_high100", "ipLock")]
    assert abs(ap_ip100 - 0.2064) < 1e-4, f"ipLock ≤100 nM pooled AP={ap_ip100}"
    # Labels live inside the axes so they do not collide with the preserved
    # reference panel title (which sits just above this plotting window).
    ax_f1.legend(loc="upper right", fontsize=5.2, frameon=False, handlelength=1.1,
                 labelspacing=0.22, borderaxespad=0.2,
                 title="Pooled PR (pooled AP = 0.206)\n≤100 nM", title_fontsize=5.6)
    ax_f2.text(0.98, 0.96, "Pooled PR\n≤10 nM", transform=ax_f2.transAxes,
               ha="right", va="top", fontsize=5.8, fontweight="bold",
               color=PAL["charcoal"],
               bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6), zorder=7)

    macro_ap = {}
    target_counts = {}
    for col in ("label_high100", "label_cao_sc50_10nM"):
        obs = dev.groupby("target")[col].apply(lambda s: bool(s.notna().any()))
        pos = dev.groupby("target")[col].apply(lambda s: bool((s == 1).any()))
        target_counts[col] = (int((obs & pos).sum()), int(obs.sum()))
        for m, _, _ in pr_methods:
            macro_ap[(col, m)], _ = target_level_ap(dev, col, m)
    macro_ip100 = macro_ap[("label_high100", "ipLock")]
    assert abs(macro_ip100 - 0.359) < 5e-4, f"ipLock ≤100 nM macro-AP={macro_ip100}"
    assert target_counts["label_high100"] == (6, 7), target_counts["label_high100"]
    assert target_counts["label_cao_sc50_10nM"] == (2, 7), target_counts["label_cao_sc50_10nM"]

    m_right = ["ipLock", "ipSAE_min", "neg_min_pAE", "dSASA"]
    bar_h = 0.34
    for i, m in enumerate(m_right):
        v100 = 100.0 * macro_ap[("label_high100", m)]
        v10 = 100.0 * macro_ap[("label_cao_sc50_10nM", m)]
        ax_f3.barh(i - bar_h / 2, v100, height=bar_h, color=PAL["navy"], alpha=0.92,
                   label="≤100 nM" if i == 0 else None)
        ax_f3.barh(i + bar_h / 2, v10, height=bar_h, color=PAL["steel"], alpha=0.70,
                   label="≤10 nM" if i == 0 else None)
    ax_f3.set_yticks(range(len(m_right)))
    ax_f3.set_yticklabels([method_label(m) for m in m_right], fontsize=5.0, fontweight="bold")
    ax_f3.tick_params(axis="y", pad=1.0)
    ax_f3.set_ylim(len(m_right) - 0.45, -1.15)
    ax_f3.set_xlim(0, 45)
    ax_f3.set_xlabel("Macro-AP (%)", fontsize=7.2, fontweight="bold", labelpad=1)
    ax_f3.text(0.02, 0.985, "Macro-AP = 0.359\n6/7 pos. (≤100 nM)\n2/7 pos. (≤10 nM)",
               transform=ax_f3.transAxes, ha="left", va="top", fontsize=5.4,
               fontweight="bold", color=PAL["charcoal"], linespacing=1.05, zorder=7)
    ax_f3.legend(loc="lower right", fontsize=5.2, frameon=False, handlelength=0.9,
                 borderaxespad=0.0)
    style_ax(ax_f3, grid="x"); ax_f3.tick_params(axis="x", labelsize=6.2)

    save_figure(fig, OUT_DIR, "Figure2", dpi=300, tight=False)

if __name__ == "__main__":
    main()
