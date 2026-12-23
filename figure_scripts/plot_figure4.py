"""Paper 3 Figure 4 — Exact-Canvas Hybrid Composite (1:1 Reference + Real Data)."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from matplotlib.colors import TwoSlopeNorm

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from style_nsc import (
    PAL, CMAP_BLUE, CMAP_DIV, init_ref_canvas, mount_ax, mask_rect, patch_text, style_ax, save_figure
)

REF_PATH = os.path.join(BASE, "assets", "ref", "paper3 figure4.jpeg")
DATA_DIR = os.path.join(BASE, "data")
OUT_DIR  = os.path.abspath(os.environ.get("PAPER3_FIG_OUT", os.path.join(BASE, "figures")))
SOURCE_DIR = os.path.abspath(
    os.environ.get("PAPER3_SOURCE_DIR",
                   os.path.join(BASE, "..", "..", "02_原始数据", "07_figure_source_data"))
)

def tie_aware_hits(y, s, maxk=20):
    """Expected Hits@k under random tie-breaking (frozen benchmark definition)."""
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
    # Remove residual reference text in the bottom gap under panel e.
    mask_rect(ax_bg, 0.515, 0.000, 0.650, 0.050, color="white", zorder=2)

    # Panel a left/middle 3D mesoscopic illustrations, Panel b left flowchart,
    # and Panel e left VHH 3D cartoon remain 100% pixel-identical to the reference!
    # Cleanly fix the tiny garbled caption under Panel e left & right
    patch_text(ax_bg, 0.018, 0.012, 0.275, 0.042,
               "Compact VHH CDR3 loop binding target\npocket (FGF1), showing short rigid-body\nleverage arm.",
               fontsize=7.2, weight="bold", color=PAL["charcoal"], ha="left")
    patch_text(ax_bg, 0.290, 0.012, 0.515, 0.042,
               "Compact genuine binders penalized for\nshort leverage; Soft-AND propagates\nan unintended veto.",
               fontsize=7.2, weight="bold", color=PAL["charcoal"], ha="center")

    dev = pd.read_csv(os.path.join(DATA_DIR, "dev_static_5350_method_scores.csv"))
    ext = pd.read_csv(os.path.join(DATA_DIR, "external_5820_method_scores.csv"))
    sw  = pd.read_csv(os.path.join(DATA_DIR, "task1_slice_metrics_wide.csv"))
    f15 = pd.read_csv(os.path.join(DATA_DIR, "focal15_composite_rankings.csv"))
    rob = pd.read_csv(os.path.join(DATA_DIR, "scale_law_4a_robustness_per_target.csv"))

    # ── Panel a (right): Development Performance Radar (STILL v1.0 vs ipLock) ──
    ax_ar = mount_ax(fig, ax_bg, 0.782, 0.735, 0.942, 0.870,
                     mask_box=(0.745, 0.700, 0.985, 0.890), polar=True)
    dev_sw = sw[sw["slice"] == "Dev ALL5"].set_index("method")
    # Normalized 5 axes: Hits@1, Hits@10, AUPRC, AUROC, 0.5Å r
    assert {"STILL_v1", "ipLock"} <= set(dev_sw.index)
    v1_h1 = float(dev_sw.loc["STILL_v1", "Hits@1"])
    v1_h10 = float(dev_sw.loc["STILL_v1", "Hits@10"])
    v1_ap = float(dev_sw.loc["STILL_v1", "AUPRC"])
    v1_au = float(dev_sw.loc["STILL_v1", "AUROC"])
    stab_mean = rob.groupby("method")["spearman_static_4a"].mean()
    assert {"STILL_v1", "ipLock"} <= set(stab_mean.index)
    v1_r = float(stab_mean.loc["STILL_v1"])
    ip_r = float(stab_mean.loc["ipLock"])
    assert abs(v1_r - 0.986) < 1e-3 and abs(ip_r - 0.993) < 1e-3
    vals_v1 = [v1_h1 / 30.0, v1_h10 / 160.0, v1_ap / 0.50, v1_au / 0.75, v1_r]
    vals_ip = [float(dev_sw.loc["ipLock", "Hits@1"]) / 30.0, float(dev_sw.loc["ipLock", "Hits@10"]) / 160.0,
               float(dev_sw.loc["ipLock", "AUPRC"]) / 0.50, float(dev_sw.loc["ipLock", "AUROC"]) / 0.75, ip_r]
    ang = np.linspace(0, 2 * np.pi, 5, endpoint=False)
    ang_c = np.append(ang, ang[0])
    ax_ar.set_theta_offset(np.pi / 2); ax_ar.set_theta_direction(-1)
    ax_ar.plot(ang_c, vals_v1 + [vals_v1[0]], color=PAL["teal"], lw=2.0, label="STILL v1.0")
    ax_ar.fill(ang_c, vals_v1 + [vals_v1[0]], color=PAL["teal"], alpha=0.25)
    ax_ar.plot(ang_c, vals_ip + [vals_ip[0]], color=PAL["navy"], lw=1.4, ls="--", label="ipLock")
    ax_ar.set_xticks(ang)
    ax_ar.set_xticklabels([f"Hits@1\n({int(round(v1_h1))})", f"Hits@10\n({int(round(v1_h10))})",
                           f"AUPRC\n({v1_ap:.3f})", f"AUROC\n({v1_au:.3f})", f"0.5Å r\n({v1_r:.3f})"],
                          fontsize=7.6, fontweight="bold")
    ax_ar.set_yticklabels([]); ax_ar.set_ylim(0, 1.08)

    # ── Panel b (right): STILL v1.0 score vs experimental binding affinity (-log10 Kd) ──
    ax_br = mount_ax(fig, ax_bg, 0.398, 0.488, 0.568, 0.614,
                     mask_box=(0.352, 0.452, 0.580, 0.625))
    kd_sub = dev[dev["kd_nM"].notna() & (dev["kd_nM"] > 0) & dev["STILL_v1"].notna()].copy()
    assert len(kd_sub) == 1299, f"Expected 1,299 Kd-labelled designs, got {len(kd_sub)}"
    kd_by_cohort = kd_sub["cohort"].value_counts().to_dict()
    assert kd_by_cohort == {"PB": 953, "AN": 346}, kd_by_cohort
    kd_sub["pkd"] = -np.log10(kd_sub["kd_nM"] * 1e-9)
    sub_s = kd_sub.sample(n=min(240, len(kd_sub)), random_state=42)
    assert len(sub_s) == 240
    ax_br.scatter(sub_s["pkd"], sub_s["STILL_v1"], s=16, color=PAL["navy"], alpha=0.55, edgecolors="none")
    z = np.polyfit(kd_sub["pkd"], kd_sub["STILL_v1"], 1)
    xg = np.linspace(kd_sub["pkd"].quantile(0.02), kd_sub["pkd"].quantile(0.98), 80)
    yg = np.polyval(z, xg)
    ax_br.plot(xg, yg, color=PAL["navy"], lw=1.8)
    ax_br.text(0.96, 0.08,
               f"n = {len(kd_sub):,}\n"
               f"({kd_by_cohort['AN']} Anthropic + {kd_by_cohort['PB']} ProteinBase)\n"
               "240 points shown",
               transform=ax_br.transAxes, ha="right", fontsize=6.8, fontweight="bold",
               color=PAL["charcoal"], linespacing=1.05)
    ax_br.set_xlabel("Experimental pKd (-log10 M)", fontsize=9.2, fontweight="bold")
    ax_br.set_ylabel("STILL v1.0 score", fontsize=9.2, fontweight="bold")
    style_ax(ax_br, grid="xy"); ax_br.tick_params(labelsize=8.2)

    # ── Panel c: Cross-Predictor Blind Failure Slopegraph (Dev ALL5 -> Unseen External) ──
    ax_c = mount_ax(fig, ax_bg, 0.642, 0.480, 0.892, 0.618,
                    mask_box=(0.592, 0.452, 0.985, 0.625))
    # Exact STILL_v1 ranks among the 15-method focal set, read directly from
    # focal15_composite_rankings.csv (the file is updated for the corrected slice).
    v1_dev = f15[(f15["focal"] == "STILL_v1") & (f15["method"] == "STILL_v1") & (f15["slice"] == "Dev ALL5")].iloc[0]
    v1_ext = f15[(f15["focal"] == "STILL_v1") & (f15["method"] == "STILL_v1") & (f15["slice"] == "UNSEEN_TARGET")].iloc[0]
    metrics_c = [
        ("AUROC", "rank_AUROC", PAL["navy"]),
        ("Hits@10", "rank_Hits10", PAL["steel"]),
        ("EF@10", "rank_EF10", PAL["ochre"]),
        ("AUPRC", "rank_AUPRC", PAL["burgundy"]),
    ]
    label_offsets = {"AUROC": -0.28, "Hits@10": -0.04, "AUPRC": 0.18, "EF@10": 0.38}
    for met, rcol, col in metrics_c:
        r_dev = float(v1_dev[rcol])
        r_ext = float(v1_ext[rcol])
        ax_c.plot([0, 1], [r_dev, r_ext], "-o", color=col, lw=2.0, ms=6.0)
        ax_c.text(1.05, r_ext + label_offsets[met], f"{met} (#{r_ext:g})", va="center",
                  fontsize=8.8, fontweight="bold", color=col)
    ax_c.text(
        0.50, 14.3,
        f"Cross-Predictor Degradation:\nComposite #{v1_dev['composite_rank']:g} \u2192 #{v1_ext['composite_rank']:g}/15",
        ha="center", va="center", fontsize=8.2, fontweight="bold", color=PAL["burgundy"],
    )
    ax_c.set_xticks([0, 1]); ax_c.set_xticklabels(["Development\n(AF2/Boltz)", "Unseen External"],
                                                  fontsize=9.8, fontweight="bold")
    ax_c.set_ylabel("Focal-15 Rank", fontsize=10.2, fontweight="bold")
    ax_c.set_ylim(15.5, 0.5); ax_c.set_xlim(-0.15, 1.55)
    style_ax(ax_c, grid="y")

    # ── Panel d: Mechanistic Root Cause 1 (S_harm Drift KDE + S_harm vs w_phys 2D Contour) ──
    mask_rect(ax_bg, 0.012, 0.232, 0.988, 0.415, color="white", zorder=2)
    ax_d1 = fig.add_axes([0.062, 0.276, 0.285, 0.132], zorder=4)
    sh_dev = dev["S_harm"].dropna().values
    sh_ext = ext["S_harm"].dropna().values
    xs_s = np.linspace(0.0, 1.0, 200)
    ax_d1.axvspan(0.30, 0.65, color=PAL["sand"], alpha=0.28, zorder=0)
    kd_d = gaussian_kde(sh_dev)(xs_s); kd_e = gaussian_kde(sh_ext)(xs_s)
    ax_d1.fill_between(xs_s, kd_d, color=PAL["navy"], alpha=0.24)
    ax_d1.plot(xs_s, kd_d, color=PAL["navy"], lw=1.8, label="Development (AF2/Boltz)")
    ax_d1.fill_between(xs_s, kd_e, color=PAL["ochre"], alpha=0.28)
    ax_d1.plot(xs_s, kd_e, color=PAL["ochre"], lw=1.8, label="External Cohort")
    ax_d1.set_xlabel("S_harm", fontsize=10.2, fontweight="bold")
    ax_d1.set_ylabel("Kernel density", fontsize=10.2, fontweight="bold")
    ax_d1.legend(loc="upper left", fontsize=8.2, frameon=False)
    style_ax(ax_d1, grid="y"); ax_d1.tick_params(labelsize=8.8)

    ax_d2 = fig.add_axes([0.422, 0.276, 0.295, 0.132], zorder=4)
    sub_w = ext[["S_harm", "w_phys"]].dropna()
    xg, yg = np.mgrid[0.0:1.0:60j, 0.2:0.9:60j]
    if len(sub_w) >= 20:
        try:
            Zw = gaussian_kde(np.vstack([sub_w["S_harm"].values, sub_w["w_phys"].values]))(
                np.vstack([xg.ravel(), yg.ravel()])).reshape(xg.shape)
            cf = ax_d2.contourf(xg, yg, Zw / max(Zw.max(), 1e-6), levels=8, cmap=CMAP_BLUE)
            cax = fig.add_axes([0.728, 0.276, 0.014, 0.132], zorder=5)
            fig.colorbar(cf, cax=cax)
        except Exception:
            pass
    ax_d2.axhline(0.55, color=PAL["burgundy"], ls="--", lw=1.2)
    ax_d2.text(0.04, 0.57, "w_phys = 0.55", fontsize=9.0, fontweight="bold", color=PAL["burgundy"])
    ax_d2.set_xlabel("S_harm", fontsize=10.2, fontweight="bold")
    ax_d2.set_ylabel("Phase-switch w_phys", fontsize=9.8, fontweight="bold")
    style_ax(ax_d2, grid="xy"); ax_d2.tick_params(labelsize=8.8)

    # Clean callout box on the right of Panel d. Report both cohort x target
    # (the grouping used in the plot) and the raw-target-name grouping, plus
    # the binary-labelled non-AbGround subset, with exact counts.
    med_ct = ext.groupby(["cohort", "target"])["w_phys"].median()
    med_t = ext.groupby("target")["w_phys"].median()
    nb = ext[(ext["cohort"] != "ABG") & ext["label"].notna()]
    med_nb = nb.groupby(["cohort", "target"])["w_phys"].median()
    n_ct, d_ct = int((med_ct > 0.55).sum()), len(med_ct)
    n_t, d_t = int((med_t > 0.55).sum()), len(med_t)
    n_nb, d_nb = int((med_nb > 0.55).sum()), len(med_nb)
    assert (n_ct, d_ct, n_t, d_t, n_nb, d_nb) == (24, 49, 24, 48, 21, 24), (
        n_ct, d_ct, n_t, d_t, n_nb, d_nb
    )
    ax_bg.text(0.885, 0.345,
               f"{n_ct}/{d_ct} external cohort×target\nmedians > w_phys = 0.55\n"
               f"({n_t}/{d_t} = {100.0*n_t/d_t:.1f}% by raw target name;\n"
               f"binary-labelled non-AbGround:\n{n_nb}/{d_nb} = {100.0*n_nb/d_nb:.1f}%)",
               ha="center", va="center", fontsize=6.6, fontweight="bold", color=PAL["charcoal"],
               linespacing=1.04,
               bbox=dict(fc="#F5F7FA", ec=PAL["gray"], lw=0.9, boxstyle="round,pad=0.45"), zorder=5)

    # ── Panel e (right): 6-DoF Rigid-Body (z_C / E_rigid) Violin on BENCHBENCH ──
    ax_er = mount_ax(fig, ax_bg, 0.328, 0.072, 0.498, 0.178,
                     mask_box=(0.285, 0.038, 0.515, 0.198))
    bb = ext[ext["cohort"] == "BENCHBENCH"].copy()
    assert len(bb) == 2853, f"Expected 2,853 BENCHBENCH records, got {len(bb)}"
    n_pos = int((bb["label"] == 1).sum())
    n_neg = int((bb["label"] == 0).sum())
    assert (n_pos, n_neg) == (182, 2671), (n_pos, n_neg)
    assert bb["target"].nunique() == 17
    v_neg = bb.loc[bb["label"] == 0, "z_C"].dropna().values
    v_pos = bb.loc[bb["label"] == 1, "z_C"].dropna().values
    vp = ax_er.violinplot([v_neg, v_pos], positions=[0, 1], widths=0.65, showmeans=False, showmedians=False, showextrema=False)
    for body, col in zip(vp["bodies"], [PAL["ice"], PAL["steel"]]):
        body.set_facecolor(col); body.set_edgecolor(PAL["charcoal"]); body.set_lw(0.9); body.set_alpha(0.75)
    for p, v in zip([0, 1], [v_neg, v_pos]):
        if len(v):
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            ax_er.plot([p, p], [q1, q3], color=PAL["charcoal"], lw=2.8)
            ax_er.plot([p - 0.14, p + 0.14], [med, med], color="white", lw=1.6)
    ax_er.set_xticks([0, 1])
    ax_er.set_xticklabels([f"Non-binder\n(n={len(v_neg)})", f"True binder\n(n={len(v_pos)})"], fontsize=8.4, fontweight="bold")
    ax_er.set_ylabel("E_rigid (z_C)", fontsize=9.8, fontweight="bold")
    ax_er.set_title("BenchBench-VHH", fontsize=9.5, fontweight="bold", pad=3)
    style_ax(ax_er, grid="y"); ax_er.tick_params(axis="y", labelsize=8.2)

    # ── Panel f: fully data-derived BENCHBENCH failure-indicator matrix + pooled bar ──
    mask_rect(ax_bg, 0.520, 0.012, 0.988, 0.198, color="white", zorder=2)

    def _indicator_stats(g):
        n = int(len(g))
        npos = int((g["label"] == 1).sum())
        y = (g["label"].to_numpy() > 0).astype(int)
        assert g["STILL_v1"].notna().all() and g["STILL_v2"].notna().all()
        h10_v1 = float(tie_aware_hits(y, g["STILL_v1"].to_numpy(float), 10)[-1])
        h10_v2 = float(tie_aware_hits(y, g["STILL_v2"].to_numpy(float), 10)[-1])
        return {
            "n": n,
            "npos": npos,
            "w_phys": int((g["w_phys"] > 0.55).sum()),
            "z_c": int(((g["label"] == 1) & (g["z_C"] < -0.5)).sum()),
            "n_bb": int((g["n_bb"] > 0).sum()),
            "h10_v1": h10_v1,
            "h10_v2": h10_v2,
            "delta_h10": h10_v2 - h10_v1,
        }

    assert len(bb) == 2853 and int((bb["label"] == 1).sum()) == 182
    f_stat = bb.groupby("target").agg(n=("label", "size"), npos=("label", "sum")).sort_values(
        ["npos", "n"], ascending=[False, False]
    )
    rep_targets = f_stat.head(4).index.tolist()
    assert len(rep_targets) == 4
    print("[Fig4f] BENCHBENCH representative cohort:target IDs:",
          [f"BENCHBENCH:{t}" for t in rep_targets])

    per_target_stats = {t: _indicator_stats(bb[bb["target"] == t]) for t in f_stat.index}
    pooled_stats = {
        k: sum(per_target_stats[t][k] for t in f_stat.index)
        for k in ("n", "npos", "w_phys", "z_c", "n_bb", "h10_v1", "h10_v2", "delta_h10")
    }
    assert (pooled_stats["n"], pooled_stats["npos"]) == (2853, 182)
    wide_v1 = float(sw.loc[(sw["slice"] == "BENCHBENCH") & (sw["method"] == "STILL_v1"), "Hits@10"].iloc[0])
    wide_v2 = float(sw.loc[(sw["slice"] == "BENCHBENCH") & (sw["method"] == "STILL_v2"), "Hits@10"].iloc[0])
    assert abs(pooled_stats["h10_v1"] - wide_v1) < 1e-6, (pooled_stats["h10_v1"], wide_v1)
    assert abs(pooled_stats["h10_v2"] - wide_v2) < 1e-6, (pooled_stats["h10_v2"], wide_v2)

    indicator_specs = [
        ("w_phys", "n", "w_phys > 0.55",
         "records with w_phys > 0.55 / all records"),
        ("z_c", "npos", "z_C < -0.5\n(true positives)",
         "true positives with z_C < -0.5 / all true positives"),
        ("n_bb", "n", "n_bb > 0",
         "records with n_bb > 0 / all records"),
        ("delta_h10", "npos", "Top-10 recovery\n(v2.0 - v1.0) / n_pos",
         "[tie-aware Hits@10(STILL_v2) - Hits@10(STILL_v1)] / npos"),
    ]

    def _assemble(s):
        out = []
        for key, den_key, _, _ in indicator_specs:
            num = s[key]
            den = s[den_key]
            out.append((num, den, num / den))
        return out

    cells = {t: _assemble(per_target_stats[t]) for t in rep_targets}
    pooled = _assemble(pooled_stats)
    rate_mat = np.array([[cells[t][i][2] for t in rep_targets] for i in range(4)], dtype=float)
    num_mat = np.array([[cells[t][i][0] for t in rep_targets] for i in range(4)], dtype=float)
    den_mat = np.array([[cells[t][i][1] for t in rep_targets] for i in range(4)], dtype=float)

    def _fmt_num(v, signed=False):
        if abs(v - round(v)) < 1e-9:
            return f"{int(round(v)):+d}" if signed else f"{int(round(v))}"
        return f"{v:+.1f}" if signed else f"{v:.1f}"

    ax_fm = fig.add_axes([0.655, 0.060, 0.205, 0.133], zorder=4)
    norm = TwoSlopeNorm(vmin=-0.25, vcenter=0.0, vmax=1.0)
    ax_fm.imshow(rate_mat, cmap=CMAP_DIV, norm=norm, aspect="auto")
    for r in range(4):
        for c in range(4):
            num, den, rate = num_mat[r, c], den_mat[r, c], rate_mat[r, c]
            ax_fm.text(c, r, f"{_fmt_num(num, signed=(r == 3))}/{_fmt_num(den)}\n{rate*100:.1f}%",
                       ha="center", va="center", fontsize=6.2, fontweight="bold",
                       color="white" if abs(rate) > 0.55 else PAL["charcoal"], linespacing=1.05)
    ax_fm.set_yticks(range(4))
    ax_fm.set_yticklabels([s[2] for s in indicator_specs], fontsize=6.8, fontweight="bold")
    ax_fm.set_xticks(range(4))
    ax_fm.set_xticklabels(rep_targets, fontsize=6.6, fontweight="bold")
    ax_fm.set_xlabel("BenchBench:<target> (top 4 by TPs)",
                     fontsize=6.4, fontweight="bold", labelpad=2)

    ax_fb = fig.add_axes([0.875, 0.060, 0.095, 0.133], zorder=4)
    pooled_pct = [v[2] * 100.0 for v in pooled]
    ax_fb.barh(range(4), pooled_pct, height=0.58,
               color=[PAL["navy"], PAL["steel"], PAL["gray"], PAL["lightgray"]])
    for i, (num, den, rate) in enumerate(pooled):
        ax_fb.text(rate * 100.0 + 3.0, i, f"{rate*100:.1f}%\n{_fmt_num(num, signed=(i == 3))}/{_fmt_num(den)}",
                   va="center", fontsize=5.8, fontweight="bold", color=PAL["charcoal"],
                   linespacing=1.0)
    ax_fb.set_ylim(3.5, -0.5); ax_fb.set_yticks([]); ax_fb.set_xlim(0, 150)
    ax_fb.set_xlabel("Pooled (%)", fontsize=7.0, fontweight="bold", labelpad=2)
    ax_fb.set_title("Pooled\n(all 2,853; 17 targets)", fontsize=6.6, fontweight="bold", pad=2)
    style_ax(ax_fb, grid="x"); ax_fb.tick_params(axis="x", labelsize=6.2)

    source_rows = []
    for t in rep_targets:
        for i, (key, den_key, label, definition) in enumerate(indicator_specs):
            source_rows.append({
                "cohort": "BENCHBENCH",
                "target": t,
                "cohort_target": f"BENCHBENCH:{t}",
                "scope": "target",
                "indicator": label.replace("\n", " "),
                "numerator": num_mat[i, rep_targets.index(t)],
                "denominator": den_mat[i, rep_targets.index(t)],
                "rate": rate_mat[i, rep_targets.index(t)],
                "n": per_target_stats[t]["n"],
                "npos": per_target_stats[t]["npos"],
                "hits10_still_v1": per_target_stats[t]["h10_v1"],
                "hits10_still_v2": per_target_stats[t]["h10_v2"],
                "delta_hits10": per_target_stats[t]["delta_h10"],
                "definition": definition,
                "source_file": "external_5820_method_scores.csv",
            })
    for i, (key, den_key, label, definition) in enumerate(indicator_specs):
        num, den, rate = pooled[i]
        source_rows.append({
            "cohort": "BENCHBENCH",
            "target": "ALL_BENCHBENCH",
            "cohort_target": "BENCHBENCH:ALL",
            "scope": "pooled_all_BENCHBENCH",
            "indicator": label.replace("\n", " "),
            "numerator": num,
            "denominator": den,
            "rate": rate,
            "n": pooled_stats["n"],
            "npos": pooled_stats["npos"],
            "hits10_still_v1": pooled_stats["h10_v1"],
            "hits10_still_v2": pooled_stats["h10_v2"],
            "delta_hits10": pooled_stats["delta_h10"],
            "definition": definition,
            "source_file": "external_5820_method_scores.csv",
        })
    src_f = pd.DataFrame(source_rows)
    assert len(src_f) == 20
    os.makedirs(SOURCE_DIR, exist_ok=True)
    src_f.to_csv(os.path.join(SOURCE_DIR, "fig4f_source_data.csv"), index=False)
    print(f"[Fig4f] wrote {os.path.join(SOURCE_DIR, 'fig4f_source_data.csv')} "
          f"({len(src_f)} rows; 4 tasks x 4 indicators + 4 pooled)")

    save_figure(fig, OUT_DIR, "Figure4", dpi=300, tight=False)

if __name__ == "__main__":
    main()
