"""Paper 3 Figure 6 — Exact-Canvas Hybrid Composite (1:1 Reference + Real Data)."""
import os, sys
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from style_nsc import (
    PAL, init_ref_canvas, mount_ax, mask_rect, style_ax, save_figure
)

REF_PATH = os.path.join(BASE, "assets", "ref", "paper3 figure6.jpeg")
DATA_DIR = os.path.join(BASE, "data")
OUT_DIR  = os.path.abspath(os.environ.get("PAPER3_FIG_OUT", os.path.join(BASE, "figures")))
SOURCE_DIR = os.path.abspath(
    os.environ.get("PAPER3_SOURCE_DIR",
                   os.path.join(BASE, "..", "..", "02_原始数据", "07_figure_source_data"))
)

SLICE_DISPLAY = {
    "ALL_EXTERNAL": "All external",
    "NON_ABG": "External excluding AbGround",
    "UNSEEN_TARGET": "Unseen-target",
}

def main():
    fig, ax_bg = init_ref_canvas(REF_PATH, fig_w=10.5)

    # Panel a right (Binder/Target dewetting cartoon) & bottom formula pill remain 100% pixel-identical!
    rem = pd.read_csv(os.path.join(DATA_DIR, "external_5820_still_rem_scope_p0.csv"))
    ext = pd.read_csv(os.path.join(DATA_DIR, "external_5820_method_scores.csv"))
    bc  = pd.read_csv(os.path.join(DATA_DIR, "task1_budget_curve_k1_to_10.csv"))
    sw  = pd.read_csv(os.path.join(DATA_DIR, "task1_slice_metrics_wide.csv"))
    pt  = pd.read_csv(os.path.join(DATA_DIR, "task1_per_target_metrics.csv"))
    il6 = pd.read_csv(os.path.join(DATA_DIR, "il6r_96_master_table.csv"))

    # ── Panel a (left): Analytical REM Null-Shift Distribution (real z_REM) ──
    ax_al = mount_ax(fig, ax_bg, 0.052, 0.742, 0.268, 0.895,
                     mask_box=(0.015, 0.718, 0.278, 0.908))
    z_tn = rem.loc[rem["label"] == 0, "z_REM"].dropna().values
    z_tp = rem.loc[rem["label"] == 1, "z_REM"].dropna().values
    xs = np.linspace(-3.5, 4.5, 200)
    k_tn = gaussian_kde(np.clip(z_tn, -4, 5))(xs)
    k_tp = gaussian_kde(np.clip(z_tp, -4, 5))(xs)
    assert len(z_tn) == 4029 and len(z_tp) == 310, (len(z_tn), len(z_tp))
    ax_al.fill_between(xs, k_tn, color=PAL["lilac"], alpha=0.45)
    ax_al.plot(xs, k_tn, color=PAL["plum"], lw=1.6, label="Observed external negatives")
    ax_al.fill_between(xs, k_tp, color=PAL["teal"], alpha=0.35)
    ax_al.plot(xs, k_tp, color=PAL["navy"], lw=1.8, label="Observed external positives")
    ax_al.axvline(np.median(z_tn), color=PAL["gray"], ls="--", lw=1.0)
    ax_al.axvline(np.median(z_tp), color=PAL["navy"], ls="-", lw=1.2)
    ax_al.set_xlabel("z_REM (SCOPe 2.08 null)", fontsize=9.0, fontweight="bold")
    ax_al.set_ylabel("Density", fontsize=9.0, fontweight="bold")
    ax_al.set_yticks([])
    ax_al.legend(loc="upper right", fontsize=6.8, frameon=True, facecolor="white",
                  edgecolor="none", framealpha=0.92)
    style_ax(ax_al)

    # ── Panel b: Unseen-Target Discovery Barcode + Rescue Frontier (k = 1..10) ──
    mask_rect(ax_bg, 0.505, 0.638, 0.988, 0.922, color="white", zorder=2)
    ax_bt = fig.add_axes([0.585, 0.842, 0.378, 0.068], zorder=4)
    # Canonical UNSEEN_TARGET only (exclude the preserved legacy slice).
    ptu = pt[pt["slice"] == "UNSEEN_TARGET"].copy()
    pos_targets = set(ptu.groupby("target")["npos"].first().pipe(lambda s: s[s > 0]).index)
    tg_scores = (
        ptu[ptu["method"] == "ipLock"]
        .groupby("target", as_index=False)["Hits@3"]
        .mean()
    )
    unseen_tgs = (
        tg_scores[tg_scores["target"].isin(pos_targets)]
        .sort_values("Hits@3", ascending=False)["target"]
        .tolist()
    )
    m_bar = ["STILL_REM", "STILL_v2", "ipLock", "ipSAE_min"]
    # Build 4x20 binary/tier matrix (2 = Top-3 hit, 1 = Top-5 hit, 0 = miss)
    assert len(unseen_tgs) == 16, f"Expected 16 positive unseen targets, got {len(unseen_tgs)}"
    for m in m_bar:
        assert (ptu["method"] == m).any(), f"Missing method {m} in UNSEEN_TARGET"
    mat_b = np.zeros((4, len(unseen_tgs)))
    for ri, m in enumerate(m_bar):
        sub = ptu[ptu["method"] == m].groupby("target", as_index=True).max(numeric_only=True)
        for ci, t in enumerate(unseen_tgs):
            assert t in sub.index, f"Missing target {t} for {m}"
            h3 = float(sub.loc[t, "Hits@3"])
            h5 = float(sub.loc[t, "Hits@5"])
            mat_b[ri, ci] = 2 if h3 > 0 else (1 if h5 > 0 else 0)
    from matplotlib.colors import ListedColormap
    cmap_b = ListedColormap(["#E9ECEF", PAL["teal"], PAL["navy"]])
    ax_bt.imshow(mat_b, cmap=cmap_b, vmin=0, vmax=2, aspect="auto")
    ax_bt.set_yticks(range(4)); ax_bt.set_yticklabels(["STILL-REM", "STILL v2.0", "ipLock", "ipSAE_min"], fontsize=8.4, fontweight="bold")
    ax_bt.set_xticks(range(len(unseen_tgs)))
    ax_bt.set_xticklabels(unseen_tgs, fontsize=5.0, fontweight="bold", color=PAL["charcoal"])
    ax_bt.tick_params(axis="x", length=0, pad=0.6)
    ax_bt.set_title(f"Unseen positive targets (N = {len(unseen_tgs)}): navy Top-3, teal Top-5, white = no Top-5 hit", fontsize=6.4, fontweight="bold", pad=3)
    for k in range(len(unseen_tgs) + 1): ax_bt.axvline(k - 0.5, color="white", lw=0.7)
    for k in range(5):  ax_bt.axhline(k - 0.5, color="white", lw=0.9)

    ax_bb = fig.add_axes([0.585, 0.672, 0.378, 0.135], zorder=4)
    bc_u = bc[bc["slice"] == "UNSEEN_TARGET"]
    assert len(bc_u) > 0, "Missing UNSEEN_TARGET budget curves"
    bc_styles = [("STILL_REM", PAL["navy"], 2.2), ("STILL_v2", PAL["burgundy"], 1.8),
                 ("ipLock", PAL["teal"], 1.6), ("ipSAE_min", PAL["steel"], 1.4)]
    for m_key, col, lw in bc_styles:
        sub = bc_u[bc_u["method"] == m_key].sort_values("k")
        assert len(sub) > 0, f"Missing budget curve for {m_key}"
        ax_bb.step(sub["k"], sub["rescue_rate"] * 100.0, where="post", color=col, lw=lw, label=m_key.replace("_", "-"))
    ax_bb.set_xlabel("Synthesis budget k (per target)", fontsize=9.8, fontweight="bold")
    ax_bb.set_ylabel("Target Rescue Rate (%)", fontsize=9.6, fontweight="bold")
    ax_bb.set_xlim(1, 10); ax_bb.set_ylim(0, 105)
    style_ax(ax_bb, grid="xy")
    ax_bb.legend(loc="lower right", fontsize=8.0, frameon=False)

    # ── Panel c: Directional Gain Vector Map (Macro-AUPRC vs EF@3) + Inset Bar ──
    ax_c = mount_ax(fig, ax_bg, 0.068, 0.382, 0.478, 0.592,
                    mask_box=(0.012, 0.348, 0.495, 0.602))
    slices_c = [("UNSEEN_TARGET", PAL["navy"]), ("NON_ABG", PAL["teal"]), ("ALL_EXTERNAL", PAL["burgundy"])]
    methods_c = ["ipSAE_min", "ipLock", "STILL_REM"]
    endpoint_rows = []
    for sl, col in slices_c:
        sub = sw[sw["slice"] == sl].set_index("method")
        pts = []
        for step, mk in enumerate(methods_c, start=1):
            assert mk in sub.index, f"Missing {mk} in slice {sl}"
            auprc = float(sub.loc[mk, "AUPRC"])
            ef3 = float(sub.loc[mk, "EF@3"])
            pts.append((auprc, ef3, mk))
            endpoint_rows.append({
                "slice": sl,
                "step": step,
                "method": mk,
                "role": "baseline" if step == 1 else ("intermediate" if step == 2 else "endpoint"),
                "AUPRC": auprc,
                "EF@3": ef3,
                "source_file": "task1_slice_metrics_wide.csv",
            })
        assert pts[-1][2] == "STILL_REM"
        for idx_p in range(len(pts) - 1):
            ax_c.annotate("", xy=(pts[idx_p+1][0], pts[idx_p+1][1]), xytext=(pts[idx_p][0], pts[idx_p][1]),
                          arrowprops=dict(arrowstyle="->", color=col, lw=1.8, connectionstyle="arc3,rad=0.12"))
        for px, py, mk in pts:
            mk_s = "*" if mk == "STILL_REM" else "o"
            ax_c.scatter([px], [py], s=95 if mk_s == "*" else 42, marker=mk_s,
                         color=col if mk != "ipSAE_min" else PAL["gray"], ec="white", lw=0.6, zorder=5)
        if pts:
            ax_c.text(pts[-1][0] - 0.006 if sl == "ALL_EXTERNAL" else pts[-1][0] + 0.005, pts[-1][1] + (0.08 if sl == "ALL_EXTERNAL" else 0.0), SLICE_DISPLAY.get(sl, sl), ha="right" if sl == "ALL_EXTERNAL" else "left", fontsize=8.2, fontweight="bold", color=col)
    # Enforce the exact STILL_REM unseen endpoint coordinates from the frozen table.
    unseen_end = next(r for r in endpoint_rows if r["slice"] == "UNSEEN_TARGET" and r["method"] == "STILL_REM")
    assert abs(unseen_end["AUPRC"] - 0.2343) < 1e-3, unseen_end
    assert abs(unseen_end["EF@3"] - 4.615) < 1e-3, unseen_end
    src_c = pd.DataFrame(endpoint_rows)
    assert len(src_c) == 9
    os.makedirs(SOURCE_DIR, exist_ok=True)
    src_c.to_csv(os.path.join(SOURCE_DIR, "fig6c_source_data.csv"), index=False)
    print(f"[Fig6c] STILL_REM UNSEEN_TARGET endpoint: AUPRC={unseen_end['AUPRC']:.6f}, "
          f"EF@3={unseen_end['EF@3']:.6f}")
    print(f"[Fig6c] wrote {os.path.join(SOURCE_DIR, 'fig6c_source_data.csv')} ({len(src_c)} rows)")
    ax_c.set_xlabel("Macro-AUPRC", fontsize=10.2, fontweight="bold")
    ax_c.set_ylabel("Ultra-Head EF@3", fontsize=10.2, fontweight="bold")
    style_ax(ax_c, grid="xy")

    # ── Panel d: Pool-Normalized Inflation (STILL v2.0) vs Pool-Free Separation (STILL-REM) ──
    mask_rect(ax_bg, 0.505, 0.348, 0.988, 0.602, color="white", zorder=2)
    ax_dl = fig.add_axes([0.595, 0.382, 0.175, 0.195], zorder=4)
    ax_dr = fig.add_axes([0.800, 0.382, 0.175, 0.195], zorder=4)

    groups_d = [
        ("External TP",    ext.loc[ext["label"] == 1, "STILL_v2"].dropna().values, rem.loc[rem["label"] == 1, "S_STILL_REM"].dropna().values, PAL["teal"], 2.0),
        ("External TN",    ext.loc[ext["label"] == 0, "STILL_v2"].dropna().values, rem.loc[rem["label"] == 0, "S_STILL_REM"].dropna().values, PAL["steel"], 1.0),
        ("IL-6R (0/96)",   il6["STILL_v2"].dropna().values,                        il6["S_STILL_REM"].dropna().values,                       PAL["burgundy"], 0.0),
    ]
    for name, v_l, v_r, col, yoff in groups_d:
        xl = np.linspace(-3.0, 3.0, 150)
        kl = gaussian_kde(np.clip(v_l, -3.2, 3.2))(xl)
        kl = kl / max(kl.max(), 1e-6) * 0.78
        ax_dl.fill_between(xl, yoff, yoff + kl, color=col, alpha=0.48)
        ax_dl.plot(xl, yoff + kl, color=col, lw=1.4)

        xr = np.linspace(-2.2, 0.6, 150)
        kr = gaussian_kde(np.clip(v_r, -2.5, 0.8))(xr)
        kr = kr / max(kr.max(), 1e-6) * 0.78
        ax_dr.fill_between(xr, yoff, yoff + kr, color=col, alpha=0.48)
        ax_dr.plot(xr, yoff + kr, color=col, lw=1.4)
    ax_dl.axvline(0.0, color=PAL["gray"], ls="--", lw=0.9)

    # Thresholds must use the clean UNSEEN_TARGET true-positive population
    # (same population as Fig. 6e), not the full external TP set.
    unseen_groups_d = ptu[ptu["method"] == "ipLock"][["cohort", "target"]].drop_duplicates()
    assert len(unseen_groups_d) == 17
    unseen_keys_d = set(zip(unseen_groups_d["cohort"], unseen_groups_d["target"]))
    rem_unseen = rem[rem.apply(lambda r: (r["cohort"], r["target"]) in unseen_keys_d, axis=1)
                     & rem["label"].notna()]
    assert len(rem_unseen) == 2620
    tp_unseen = rem_unseen[rem_unseen["label"] == 1]
    assert len(tp_unseen) == 160
    p25_d, p50_d = np.percentile(tp_unseen["S_STILL_REM"].dropna(), [25, 50])
    assert round(float(p25_d), 4) == -0.2183, p25_d
    assert round(float(p50_d), 4) == -0.0791, p50_d
    batch1 = il6[il6["batch"] == "batch1"]
    assert len(batch1) == 48
    n_b1_p25 = int((batch1["S_STILL_REM"] < p25_d).sum())
    n_b1_p50 = int((batch1["S_STILL_REM"] < p50_d).sum())
    assert (n_b1_p25, n_b1_p50) == (44, 48), (n_b1_p25, n_b1_p50)
    tp_all = rem[rem["label"] == 1]
    assert len(tp_all) == 310
    p25_all, p50_all = np.percentile(tp_all["S_STILL_REM"].dropna(), [25, 50])
    assert int((batch1["S_STILL_REM"] < p50_all).sum()) == 48
    assert int((batch1["S_STILL_REM"] < p25_all).sum()) == 44
    ax_dr.axvline(p25_d, color=PAL["navy"], ls="--", lw=1.0, label=f"P25 = {p25_d:.4f}")
    ax_dr.axvline(p50_d, color=PAL["charcoal"], ls=":", lw=1.0, label=f"P50 = {p50_d:.4f}")
    ax_dl.set_yticks([0.3, 1.3, 2.3]); ax_dl.set_yticklabels([f"IL-6R (n = {len(il6)})", "Ext TN", "Ext TP"], fontsize=8.8, fontweight="bold")
    ax_dr.set_yticks([])
    ax_dl.set_title("STILL v2.0\n(Pool-normalized)", fontsize=9.0, fontweight="bold")
    ax_dr.set_title("STILL-REM\n(Pool-free)", fontsize=9.0, fontweight="bold")
    ax_dl.set_xlabel("Pool z-score\n(KDE clip [-3.2, 3.2])", fontsize=7.2, fontweight="bold", labelpad=1)
    ax_dr.set_xlabel("Absolute score\n(KDE clip [-2.5, 0.8])", fontsize=7.2, fontweight="bold", labelpad=1)
    ax_dr.legend(loc="upper left", fontsize=4.4, frameon=True, facecolor="white",
                 edgecolor="none", framealpha=0.88, handlelength=0.9, labelspacing=0.20,
                 borderaxespad=0.2, title="Unseen-target TPs (n = 160)",
                 title_fontsize=4.6)
    style_ax(ax_dl); style_ax(ax_dr)

    # ── Panel e: 7-Axis White-Box Pathology Profile (Parallel Coordinates) ──
    ax_e = mount_ax(fig, ax_bg, 0.068, 0.072, 0.478, 0.292,
                    mask_box=(0.012, 0.012, 0.495, 0.302))
    pct_cols = [
        ("S_hot",   "pct_vs_unseen_target_TP_S_hot"),
        ("S_harm",  "pct_vs_unseen_target_TP_S_harm"),
        ("S_spec",  "pct_vs_unseen_target_TP_S_spec"),
        ("S_pre",   "pct_vs_unseen_target_TP_S_pre"),
        ("z_REM",   "pct_vs_unseen_target_TP_z_REM"),
        ("z_elec",  "pct_vs_unseen_target_TP_z_elec"),
        ("z_dewet", "pct_vs_unseen_target_TP_z_dewet"),
    ]
    ax_e.axhspan(25, 75, color=PAL["mint"], alpha=0.25, label="Unseen-target TP IQR (n = 160)")
    x_ax = np.arange(len(pct_cols))
    med_all = [float(il6[c].median()) for _, c in pct_cols]
    b1_top = il6.sort_values("ipTM", ascending=False).head(4)
    med_top = [float(b1_top[c].median()) for _, c in pct_cols]
    ax_e.plot(x_ax, med_all, "-o", color=PAL["ochre"], lw=2.0, ms=6.0, label="IL-6R 96-candidate median")
    ax_e.plot(x_ax, med_top, "--o", color=PAL["burgundy"], lw=2.0, ms=6.0, label="High-ipTM 0-hit top-4")
    ax_e.set_xticks(x_ax); ax_e.set_xticklabels([p[0] for p in pct_cols], fontsize=9.2, fontweight="bold")
    ax_e.set_ylabel("Percentile vs Unseen TP (%)", fontsize=9.8, fontweight="bold")
    ax_e.set_ylim(-3, 103)
    style_ax(ax_e, grid="xy")
    ax_e.legend(loc="upper right", fontsize=8.0, frameon=False)

    # ── Panel f: IL-6R Domain Track + 96-candidate diagnostic index grid ──
    mask_rect(ax_bg, 0.505, 0.012, 0.988, 0.302, color="white", zorder=2)
    # Replace the preserved reference plate-style header with the index-grid title.
    mask_rect(ax_bg, 0.522, 0.300, 0.988, 0.345, color="white", zorder=2)
    ax_bg.text(0.558, 0.326, "96-candidate diagnostic index grid (8×12)",
               ha="left", va="center", fontsize=10.4, fontweight="bold",
               color=PAL["charcoal"], zorder=5)
    ax_bg.text(0.558, 0.310, "master-table order (not physical plate coordinates)",
               ha="left", va="center", fontsize=6.4, fontweight="bold",
               color=PAL["gray"], zorder=5)
    ax_ft = fig.add_axes([0.565, 0.246, 0.400, 0.048], zorder=4)
    dom_vals = [float(il6["contacts_D1_20_112_res"].mean()), float(il6["contacts_D2_113_215_res"].mean()),
                float(il6["contacts_D3_216_320_res"].mean()), float(il6["contacts_stalk_332_355_res"].mean())]
    ax_ft.bar([0, 1, 2, 3], dom_vals, color=[PAL["steel"], PAL["burgundy"], PAL["ochre"], PAL["gray"]], alpha=0.78, width=0.62)
    ax_ft.set_xticks([0, 1, 2, 3]); ax_ft.set_xticklabels(["D1 (20-112)", "D2 (113-215)", "D3 (216-320)", "Stalk (>331)"], fontsize=8.4, fontweight="bold")
    ax_ft.set_ylabel("Contacts", fontsize=8.4, fontweight="bold")
    style_ax(ax_ft, grid="y"); ax_ft.tick_params(axis="y", labelsize=7.5)

    ax_fp = fig.add_axes([0.585, 0.068, 0.372, 0.148], zorder=4)
    il6_f = il6.head(96).reset_index(drop=True).copy()
    assert len(il6_f) == 96

    def _et_tokens(s):
        return frozenset(re.findall(r"E[1-5]", str(s)))

    il6_f["_et_set"] = il6_f["etiology_labels"].map(_et_tokens)
    class_specs = [
        (frozenset({"E1", "E2", "E3"}), "E1+E2+E3", PAL["ochre"]),
        (frozenset({"E1", "E2", "E3", "E4"}), "E1+E2+E3+E4", PAL["burgundy"]),
        (frozenset({"E2", "E3"}), "E2+E3", PAL["teal"]),
        (frozenset({"E1", "E3"}), "E1+E3", PAL["steel"]),
        (frozenset({"E2", "E3", "E4"}), "E2+E3+E4", PAL["plum"]),
    ]
    class_counts = {
        label: int((il6_f["_et_set"] == tokens).sum())
        for tokens, label, _ in class_specs
    }
    assert class_counts == {
        "E1+E2+E3": 55, "E1+E2+E3+E4": 32, "E2+E3": 6,
        "E1+E3": 2, "E2+E3+E4": 1,
    }, class_counts
    assert sum(class_counts.values()) == 96
    assert int(il6_f["_et_set"].isin({t for t, _, _ in class_specs}).sum()) == 96
    unexpr_mask = il6_f["kd_status"].eq("blank")
    assert int(unexpr_mask.sum()) == 34, int(unexpr_mask.sum())
    assert set(il6_f.loc[unexpr_mask, "batch"].astype(str)) == {"batch2"}
    color_by_set = {tokens: color for tokens, _, color in class_specs}

    for idx_w, r in il6_f.iterrows():
        rr = idx_w // 12; cc = idx_w % 12
        col_w = color_by_set[r["_et_set"]]
        ax_fp.scatter([cc], [rr], s=110, color=col_w, edgecolors=PAL["charcoal"], lw=0.6, alpha=0.88, zorder=4)
        if bool(unexpr_mask.iloc[idx_w]):
            # 34 Batch-2 candidates with no expression and no SPR measurement.
            ax_fp.scatter([cc], [rr], s=135, facecolors="none", edgecolors=PAL["charcoal"],
                          linewidths=1.8, zorder=5)
            ax_fp.text(cc, rr, "×", ha="center", va="center", fontsize=7.2,
                       fontweight="bold", color="white", zorder=6)
    ax_fp.set_xticks(range(12)); ax_fp.set_xticklabels([str(i+1) for i in range(12)], fontsize=8.0, fontweight="bold")
    ax_fp.xaxis.tick_top()
    ax_fp.set_yticks(range(8)); ax_fp.set_yticklabels(list("ABCDEFGH"), fontsize=8.4, fontweight="bold")
    ax_fp.set_xlim(-0.7, 11.7); ax_fp.set_ylim(7.7, -0.7)
    for sp in ax_fp.spines.values(): sp.set_color(PAL["gray"]); sp.set_linewidth(0.8)
    print(f"[Fig6f] exact 5-class counts: {class_counts}; unexpressed/no SPR: "
          f"{int(unexpr_mask.sum())}")

    # Clean legend below the index grid (exact, mutually exclusive classes).
    ax_fl = fig.add_axes([0.555, 0.008, 0.425, 0.050], zorder=4)
    ax_fl.axis("off")
    leg_class_rows = [
        (0.02, 0.80, "E1+E2+E3"),
        (0.50, 0.80, "E1+E2+E3+E4"),
        (0.02, 0.48, "E2+E3"),
        (0.50, 0.48, "E1+E3"),
        (0.02, 0.16, "E2+E3+E4"),
    ]
    for lx, ly, label in leg_class_rows:
        col = dict((lab, c) for _, lab, c in class_specs)[label]
        ax_fl.scatter([lx], [ly], s=44, color=col, ec=PAL["charcoal"], lw=0.5, transform=ax_fl.transAxes)
        ax_fl.text(lx + 0.035, ly, f"{label} ({class_counts[label]})",
                   transform=ax_fl.transAxes, va="center", fontsize=7.2,
                   fontweight="bold", color=PAL["charcoal"])
    ax_fl.scatter([0.50], [0.16], s=44, facecolors="none", edgecolors=PAL["charcoal"],
                  lw=1.4, transform=ax_fl.transAxes)
    ax_fl.text(0.535, 0.16, "black outline = unexpressed, no SPR (n = 34)",
               transform=ax_fl.transAxes, va="center", fontsize=6.2,
               fontweight="bold", color=PAL["charcoal"])

    save_figure(fig, OUT_DIR, "Figure6", dpi=300, tight=False)

if __name__ == "__main__":
    main()
