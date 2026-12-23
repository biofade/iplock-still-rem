"""Paper 3 Figure 5 — Exact-Canvas Hybrid Composite (1:1 Reference + Real Data)."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde, spearmanr

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from style_nsc import (
    PAL, CMAP_WARM, CMAP_BLUE, init_ref_canvas, mount_ax, mask_rect, style_ax, save_figure
)

REF_PATH = os.path.join(BASE, "assets", "ref", "paper3 figure5.jpeg")
DATA_DIR = os.path.join(BASE, "data")
OUT_DIR  = os.path.abspath(os.environ.get("PAPER3_FIG_OUT", os.path.join(BASE, "figures")))
SOURCE_DIR = os.path.abspath(
    os.environ.get("PAPER3_SOURCE_DIR",
                   os.path.join(BASE, "..", "..", "02_原始数据", "07_figure_source_data"))
)
CASE_SUMMARY = os.path.join(BASE, "..", "..", "02_原始数据", "06_case_studies",
                            "case_studies_summary.csv")

SLICE_DISPLAY = {
    "ALL_EXTERNAL": "All external",
    "NON_ABG": "External\nexcluding AbGround",
    "UNSEEN_TARGET": "Unseen-target",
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

def method_label(method):
    return METHOD_DISPLAY.get(method, method)

def main():
    fig, ax_bg = init_ref_canvas(REF_PATH, fig_w=10.5)
    # Replace reference-raster causal wording and the over-broad panel d title.
    mask_rect(ax_bg, 0.060, 0.974, 0.940, 0.992, color="white", zorder=2)
    ax_bg.text(0.5, 0.983,
               "Figure 5 | STILL v2.0 Component-ablation recovery, external enrichment and interpretable case studies",
               ha="center", va="center", fontsize=13.0, fontweight="bold",
               color=PAL["charcoal"], family="Arial", zorder=5)
    mask_rect(ax_bg, 0.085, 0.935, 0.512, 0.952, color="white", zorder=2)
    ax_bg.text(0.090, 0.944, "Component-ablation recovery: Minimal Sufficient Mesoscopic Principle",
               ha="left", va="center", fontsize=11.25, fontweight="bold",
               color=PAL["charcoal"], family="Arial", zorder=5)
    mask_rect(ax_bg, 0.265, 0.4575, 0.725, 0.4705, color="white", zorder=2)
    ax_bg.text(0.5, 0.464, "Multi-Metric Performance Summary (Development EF@10; External Hits@10)",
               ha="center", va="center", fontsize=11.0, fontweight="bold",
               color=PAL["charcoal"], family="Arial", zorder=5)
    # Reader-facing label in the preserved panel-a legend.
    mask_rect(ax_bg, 0.803, 0.825, 0.886, 0.840, color="white", zorder=2)
    ax_bg.text(0.8084, 0.8325, "ranking confidence", ha="left", va="center",
               fontsize=8.5, color="#000000", zorder=5)

    # Panel a (Sankey), Panel e left (Scorpion 3D cartoon), and Panel f left (VHH 3D cartoon)
    # remain 100% pixel-identical to the reference artwork!
    sw  = pd.read_csv(os.path.join(DATA_DIR, "task1_slice_metrics_wide.csv"))
    ext = pd.read_csv(os.path.join(DATA_DIR, "external_5820_method_scores.csv"))
    pae = pd.read_csv(os.path.join(DATA_DIR, "case01_scorpion_Cn2_pae.csv"))
    mc = pd.read_csv(os.path.join(DATA_DIR, "macro_metric_confidence_intervals.csv"))
    cs = pd.read_csv(CASE_SUMMARY)

    # ── Panel b: STILL v2.0 Head Enrichment Radar (ALL_EXTERNAL, N = 5,820) ──
    ax_b = mount_ax(fig, ax_bg, 0.115, 0.520, 0.425, 0.668,
                    mask_box=(0.015, 0.485, 0.500, 0.695), polar=True)
    sub_ext = sw[sw["slice"] == "ALL_EXTERNAL"].set_index("method")
    assert int(sub_ext.loc["ipLock", "n_designs"]) == 4339
    assert int(sub_ext.loc["ipLock", "n_pos"]) == 310
    # Correct the preserved reference title (it stated N = 5,820).
    mask_rect(ax_bg, 0.055, 0.697, 0.560, 0.736, color="white", zorder=2)
    ax_bg.text(
        0.062, 0.716,
        "STILL v2.0 Head Enrichment Across External Cohorts\n"
        "(binary-labeled subset n = 4,339 of 5,820 records)",
        ha="left", va="center", fontsize=9.8, fontweight="bold",
        color=PAL["charcoal"], linespacing=1.10, zorder=5,
    )
    axes_b = ["Hits@1", "Hits@3", "Hits@5", "Hits@10", "EF@1", "EF@10", "AUPRC", "AUROC"]
    # Normalize each axis to max across the 5 displayed methods
    m_rad = [
        ("STILL_v2", PAL["burgundy"], 2.4),
        ("ipLock",   PAL["navy"],     1.8),
        ("STILL_v1", PAL["teal"],     1.5),
        ("ipSAE_min",PAL["plum"],     1.4),
        ("ranking_confidence", PAL["steel"], 1.3),
    ]
    m_avail = [(m, c, lw) for m, c, lw in m_rad if m in sub_ext.index]
    max_ax = [max(float(sub_ext.loc[m, a]) for m, _, _ in m_avail) for a in axes_b]
    ang = np.linspace(0, 2 * np.pi, len(axes_b), endpoint=False)
    ang_c = np.append(ang, ang[0])
    ax_b.set_theta_offset(np.pi / 2); ax_b.set_theta_direction(-1)
    for m, col, lw in m_avail:
        vals = [float(sub_ext.loc[m, a]) / max(mx, 1e-6) for a, mx in zip(axes_b, max_ax)]
        ax_b.plot(ang_c, vals + [vals[0]], color=col, lw=lw, label=m)
        ax_b.fill(ang_c, vals + [vals[0]], color=col, alpha=0.14 if m == "STILL_v2" else 0.06)
    ax_b.set_xticks(ang)
    ax_b.set_xticklabels(axes_b, fontsize=8.8, fontweight="bold")
    ax_b.set_yticklabels([]); ax_b.set_ylim(0, 1.08)

    # ── Panel c: Continuous Mutational DMS (BindingGYM) Validation ──
    mask_rect(ax_bg, 0.565, 0.495, 0.988, 0.702, color="white", zorder=2)
    ax_c  = fig.add_axes([0.635, 0.525, 0.285, 0.148], zorder=4)
    ax_cr = fig.add_axes([0.924, 0.525, 0.048, 0.148], zorder=4, sharey=ax_c)
    dms = ext[ext["dms_score"].notna() & ext["STILL_v2"].notna()].copy()
    assert len(dms) == 1036, f"Expected 1,036 BindingGYM DMS variants, got {len(dms)}"
    assert set(dms["cohort"].astype(str)) == {"BINDINGGYM"}
    r_dms, _ = spearmanr(dms["dms_score"], dms["STILL_v2"])
    sc_c = ax_c.scatter(dms["dms_score"], dms["STILL_v2"], c=dms["STILL_v2"], cmap="viridis",
                        s=16, alpha=0.68, edgecolors="none", zorder=3)
    z = np.polyfit(dms["dms_score"], dms["STILL_v2"], 1)
    xg = np.linspace(dms["dms_score"].quantile(0.01), dms["dms_score"].quantile(0.99), 80)
    yg = np.polyval(z, xg)
    ax_c.plot(xg, yg, color=PAL["navy"], lw=2.0, zorder=5)
    ax_c.text(0.04, 0.93, f"Spearman r_s = {r_dms:.4f}\nn = {len(dms):,}",
              transform=ax_c.transAxes, va="top", fontsize=9.2, fontweight="bold", color=PAL["burgundy"])
    ax_c.set_xlabel("Experimental DMS log-enrichment", fontsize=9.8, fontweight="bold")
    ax_c.set_ylabel("Predicted STILL v2.0", fontsize=9.8, fontweight="bold")
    style_ax(ax_c, grid="xy"); ax_c.tick_params(labelsize=8.4)

    ys_d = np.linspace(dms["STILL_v2"].min(), dms["STILL_v2"].max(), 120)
    ax_cr.fill_betweenx(ys_d, gaussian_kde(dms["STILL_v2"].values)(ys_d), color=PAL["steel"], alpha=0.5)
    ax_cr.axis("off")

    # ── Panel d: Dev Static EF@10 CI (left) + Cumulative Hits@10 Lollipops (right) ──
    mask_rect(ax_bg, 0.012, 0.268, 0.988, 0.458, color="white", zorder=2)
    ax_d1 = fig.add_axes([0.112, 0.308, 0.165, 0.140], zorder=4)
    dev_s = sw[sw["slice"] == "Dev ALL5"].set_index("method")
    m_d1 = [("STILL_v2", PAL["burgundy"]), ("ipLock", PAL["navy"]), ("ipSAE_min", PAL["steel"])]
    for i, (m, col) in enumerate(m_d1):
        assert m in dev_s.index, f"Missing {m} in Dev ALL5"
        row = mc[(mc["slice"] == "Dev ALL5") & (mc["metric"] == "EF@10") & (mc["method"] == m)]
        assert len(row) == 1, f"Expected one frozen EF@10 CI row for {m}, got {len(row)}"
        row = row.iloc[0]
        assert int(row["n_bootstrap"]) == 10000 and int(row["seed"]) == 20261218
        assert int(row["n_targets"]) == 45
        v = float(row["point"])
        lo = float(row["ci_low"])
        hi = float(row["ci_high"])
        assert abs(v - float(dev_s.loc[m, "EF@10"])) < 1e-9
        ax_d1.errorbar([v], [i], xerr=[[v - lo], [hi - v]], fmt="o", color=col,
                       ms=7.5, lw=1.8, capsize=3.5)
        ax_d1.text(v, i - 0.25, f"{v:.3f}", ha="center", fontsize=8.8, fontweight="bold", color=col)
    ax_d1.set_yticks(range(len(m_d1))); ax_d1.set_yticklabels([method_label(m[0]) for m in m_d1], fontsize=9.2, fontweight="bold")
    ax_d1.set_ylim(len(m_d1) - 0.4, -0.6)
    ax_d1.set_xlabel("Development static EF@10\n(95% target-bootstrap CI)",
                     fontsize=8.6, fontweight="bold")
    style_ax(ax_d1, grid="x")

    ax_d2 = fig.add_axes([0.415, 0.308, 0.550, 0.140], zorder=4)
    slices_d = ["ALL_EXTERNAL", "NON_ABG", "UNSEEN_TARGET"]
    m_d2 = [("STILL_v2", PAL["burgundy"]), ("ipLock", PAL["navy"]), ("STILL_v1", PAL["teal"]), ("ipSAE_min", PAL["steel"])]
    y_cur = 0
    yticks_d, ylbls_d = [], []
    for sl in slices_d:
        sub_sl = sw[sw["slice"] == sl].set_index("method")
        yticks_d.append(y_cur + 1.5); ylbls_d.append(SLICE_DISPLAY.get(sl, sl))
        for m, col in m_d2:
            assert m in sub_sl.index, f"Missing {m} in slice {sl}"
            val = float(sub_sl.loc[m, "Hits@10"])
            ax_d2.hlines(y_cur, 0, val, color=col, lw=1.8)
            ax_d2.scatter([val], [y_cur], s=38, color=col, zorder=4)
            ax_d2.text(val + 1.8, y_cur, f"{method_label(m)} = {int(round(val))}", va="center",
                       fontsize=8.2, fontweight="bold", color=col)
            y_cur += 1
        y_cur += 1.0
    ax_d2.set_yticks(yticks_d); ax_d2.set_yticklabels(ylbls_d, fontsize=8.8, fontweight="bold")
    ax_d2.set_ylim(y_cur - 0.5, -0.8); ax_d2.set_xlim(0, 128)
    ax_d2.set_xlabel("Cumulative Hits@10", fontsize=10.2, fontweight="bold")
    style_ax(ax_d2, grid="x")

    # ── Panel e (right): Scorpion Cn2 Local Interface PAE Survival Field + Trajectory ──
    mask_rect(ax_bg, 0.338, 0.000, 0.565, 0.230, color="white", zorder=2)
    mask_rect(ax_bg, 0.200, 0.000, 0.338, 0.032, color="white", zorder=2)
    ax_e = fig.add_axes([0.352, 0.105, 0.155, 0.102], zorder=4)
    piv_pae = pae.pivot(index="i", columns="j", values="pae").values
    surv = 1.0 / (1.0 + (piv_pae / 5.0)**2)
    im_e = ax_e.imshow(surv, cmap=CMAP_WARM, vmin=0, vmax=1, aspect="auto")
    ax_e.set_xticks([]); ax_e.set_yticks([])
    ax_e.set_title("Local interface PAE\n(survival field)", fontsize=8.8, fontweight="bold", pad=3)
    cax_e = fig.add_axes([0.514, 0.105, 0.011, 0.102], zorder=5)
    cb_e = fig.colorbar(im_e, cax=cax_e); cb_e.ax.tick_params(labelsize=7.2)

    ax_et = fig.add_axes([0.342, 0.018, 0.215, 0.068], zorder=4)
    ax_et.set_xlim(0, 1); ax_et.set_ylim(0, 1); ax_et.axis("off")
    case_e = cs[cs["uid"] == "ext|scorpion_toxin|scorp_0001|static"]
    assert len(case_e) == 1, "Expected exactly one Scorpion Cn2 case row"
    case_e = case_e.iloc[0]
    assert case_e["target"] == "Cn2" and case_e["cohort"] == "SCORPION"
    r_ipsae = int(round(float(case_e["ipSAE_min_rank"])))
    r_iplock = int(round(float(case_e["ipLock_rank"])))
    assert (r_ipsae, r_iplock) == (14, 3), (r_ipsae, r_iplock)
    ax_et.text(0.5, 0.85, "Ranking trajectory (Scorpion Cn2)", ha="center", fontsize=8.6, fontweight="bold")
    ax_et.annotate("", xy=(0.82, 0.45), xytext=(0.18, 0.45),
                   arrowprops=dict(arrowstyle="->", color=PAL["navy"], lw=2.0))
    ax_et.scatter([0.18], [0.45], s=55, color=PAL["steel"], zorder=5)
    ax_et.scatter([0.82], [0.45], s=95, marker="*", color=PAL["navy"], zorder=5)
    ax_et.text(0.18, 0.10, f"ipSAE_min #{r_ipsae}", ha="center", fontsize=8.0, fontweight="bold", color=PAL["steel"])
    ax_et.text(0.82, 0.10, f"ipLock #{r_iplock} (Top-{r_iplock})", ha="center", fontsize=8.0, fontweight="bold", color=PAL["navy"])

    # ── Panel f (right): 2D Mesoscopic Field (z_B vs z_A on BENCHBENCH) + Trajectory ──
    mask_rect(ax_bg, 0.565, 0.000, 0.705, 0.080, color="white", zorder=2)
    mask_rect(ax_bg, 0.705, 0.000, 0.990, 0.230, color="white", zorder=2)
    ax_f = fig.add_axes([0.742, 0.112, 0.165, 0.102], zorder=4)
    bb = ext[ext["cohort"] == "BENCHBENCH"].dropna(subset=["z_A", "z_B"])
    assert len(bb) == 2853, f"Expected 2,853 BENCHBENCH records, got {len(bb)}"
    assert int((bb["label"] == 1).sum()) == 182

    # Fig. 5f star: exact FGF1 / bench_0685 case row, not a top-ranked TP.
    star_sel = (
        (cs["uid"] == "ext|benchbench_vhh|bench_0685|static")
        & (cs["target"] == "FGF1")
        & (cs["cohort"] == "BENCHBENCH")
    )
    assert int(star_sel.sum()) == 1, "Expected exactly one bench_0685 (FGF1) case row"
    star_row = cs.loc[star_sel].iloc[0]
    assert star_row["target"] == "FGF1"
    assert star_row["uid"] == "ext|benchbench_vhh|bench_0685|static"
    assert star_row["uid"].split("|")[-2] == "bench_0685"
    star_zA = float(star_row["z_A"])
    star_zB = float(star_row["z_B"])
    ext_star = ext[ext["uid"] == star_row["uid"]]
    assert len(ext_star) == 1
    assert abs(float(ext_star["z_A"].iloc[0]) - star_zA) < 1e-12
    assert abs(float(ext_star["z_B"].iloc[0]) - star_zB) < 1e-12
    print("[Fig5f] star row:",
          {"case_id": star_row["case_id"], "uid": star_row["uid"],
           "cohort": star_row["cohort"], "target": star_row["target"],
           "z_A": star_zA, "z_B": star_zB,
           "STILL_v1_rank": float(star_row["STILL_v1_rank"]),
           "ipLock_rank": float(star_row["ipLock_rank"]),
           "STILL_v2_rank": float(star_row["STILL_v2_rank"])})
    print(f"[Fig5f] background KDE: BENCHBENCH n={len(bb)}")
    xg, yg = np.mgrid[-2.5:2.5:50j, -2.5:2.5:50j]
    try:
        Zf = gaussian_kde(np.vstack([bb["z_B"].values, bb["z_A"].values]))(
            np.vstack([xg.ravel(), yg.ravel()])).reshape(xg.shape)
        cf_f = ax_f.contourf(xg, yg, Zf, levels=8, cmap=CMAP_WARM)
        cax_f = fig.add_axes([0.914, 0.112, 0.011, 0.102], zorder=5)
        cb_f = fig.colorbar(cf_f, cax=cax_f); cb_f.ax.tick_params(labelsize=7.2)
    except Exception:
        pass
    ax_f.scatter([star_zB], [star_zA], s=95, marker="*", color=PAL["burgundy"],
                 ec="white", lw=0.8, zorder=6, label="benchmark case 0685 (FGF1)")
    ax_f.set_xlabel("Polar/burial z_B", fontsize=8.4, fontweight="bold", labelpad=2)
    ax_f.set_ylabel("Packing z_A", fontsize=8.4, fontweight="bold", labelpad=2)
    ax_f.set_title("2D mesoscopic field\nBenchBench (n = 2,853)", fontsize=7.4, fontweight="bold", pad=2)
    ax_f.legend(loc="upper left", fontsize=5.8, frameon=False, handletextpad=0.2,
                borderaxespad=0.2)
    ax_f.tick_params(labelsize=7.2)

    ax_ft = fig.add_axes([0.718, 0.012, 0.260, 0.060], zorder=4)
    ax_ft.set_xlim(0, 1); ax_ft.set_ylim(0, 1); ax_ft.axis("off")
    ax_ft.text(0.5, 0.96, "Ranking trajectory: benchmark case 0685 (FGF1)",
               ha="center", fontsize=7.2, fontweight="bold")
    ax_ft.text(0.5, 0.76, f"background: BenchBench (n = {len(bb):,})",
               ha="center", fontsize=6.6, fontweight="bold", color=PAL["charcoal"])
    ax_ft.annotate("", xy=(0.50, 0.45), xytext=(0.14, 0.45),
                   arrowprops=dict(arrowstyle="->", color=PAL["steel"], lw=1.8))
    ax_ft.annotate("", xy=(0.86, 0.45), xytext=(0.52, 0.45),
                   arrowprops=dict(arrowstyle="->", color=PAL["burgundy"], lw=2.0))
    ax_ft.scatter([0.14, 0.50], [0.45, 0.45], s=50, color=[PAL["gray"], PAL["navy"]], zorder=5)
    ax_ft.scatter([0.86], [0.45], s=95, marker="*", color=PAL["burgundy"], zorder=5)
    v1_rank = int(round(float(star_row["STILL_v1_rank"])))
    ip_rank = int(round(float(star_row["ipLock_rank"])))
    v2_rank = int(round(float(star_row["STILL_v2_rank"])))
    ax_ft.text(0.14, 0.10, f"v1.0 #{v1_rank}", ha="center", fontsize=7.8, fontweight="bold", color=PAL["gray"])
    ax_ft.text(0.50, 0.10, f"ipLock #{ip_rank}", ha="center", fontsize=7.8, fontweight="bold", color=PAL["navy"])
    ax_ft.text(0.86, 0.10, f"v2.0 #{v2_rank}", ha="center", fontsize=7.8, fontweight="bold", color=PAL["burgundy"])

    # Source-data mapping for the 5f star (and the 5e trajectory row).
    cs_map = cs.copy()
    cs_map["bench_id"] = cs_map["uid"].astype(str).str.split("|").str[-2]
    cs_map["is_fig5f_star"] = cs_map["uid"] == star_row["uid"]
    cs_map["is_fig5e_trajectory"] = cs_map["uid"] == case_e["uid"]
    cs_map["fig5f_background_cohort"] = ""
    cs_map["fig5f_background_n"] = np.nan
    cs_map.loc[cs_map["is_fig5f_star"], "fig5f_background_cohort"] = "BENCHBENCH"
    cs_map.loc[cs_map["is_fig5f_star"], "fig5f_background_n"] = len(bb)
    cs_map["fig5f_background_n"] = cs_map["fig5f_background_n"].astype("Int64")
    keep = [
        "case_id", "case_type", "uid", "design_id", "cohort", "target", "bench_id",
        "label", "n_target_designs", "STILL_v1_rank", "ipLock_rank", "STILL_v2_rank",
        "ipSAE_min_rank", "STILL_v1_score", "ipLock_score", "STILL_v2_score",
        "ipSAE_min_score", "z_A", "z_B", "is_fig5f_star", "is_fig5e_trajectory",
        "fig5f_background_cohort", "fig5f_background_n",
    ]
    cs_map = cs_map[keep]
    assert int(cs_map["is_fig5f_star"].sum()) == 1
    assert cs_map.loc[cs_map["is_fig5f_star"], "target"].iloc[0] == "FGF1"
    os.makedirs(SOURCE_DIR, exist_ok=True)
    cs_map.to_csv(os.path.join(SOURCE_DIR, "fig5f_case_mapping.csv"), index=False)
    print(f"[Fig5f] wrote {os.path.join(SOURCE_DIR, 'fig5f_case_mapping.csv')} ({len(cs_map)} rows)")

    save_figure(fig, OUT_DIR, "Figure5", dpi=300, tight=False)

if __name__ == "__main__":
    main()
