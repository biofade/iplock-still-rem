"""Generate Supplementary Figures S5, S6, and S7 (SVG + 300-DPI PNG) for Paper 3.

Reproduces:
  - FigureS5: AN 5-seed Boltz-2 diffusion stability vs. 0.5 A perturbation stability
              and single-seed AUPRC spread vs. 5-seed mean ensembles.
  - FigureS6: Chai-1 seed-0 vs. Boltz-2 seed-0 cross-engine AUPRC and Hits@10 on AN (N=1,232).
  - FigureS7: IL-6R 35-candidate 5-seed iPTM rank trajectories and Batch 2 expression orthogonality.

Usage:
    python plot_si_figs_S5_S7.py \
        --exp2-dir data/03_an_5seed_6160 \
        --exp4-dir data/04_chai1_cross_engine \
        --exp5-dir data/05_il6r_postmortem \
        --out-dir figures
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "svg.fonttype": "path",
})

TEAL_DARK = "#0F5C6E"
TEAL_MID = "#1E8493"
TEAL_PALE = "#D9ECEF"
SLATE = "#A6B1C2"
CORAL = "#DF5A49"
ORANGE = "#E58B2B"
PURPLE = "#6A3EC8"


def plot_s5(exp2_dir: Path, out_dir: Path) -> None:
    stab = pd.read_csv(exp2_dir / "task2_stability_vs_05A_methods.csv")
    single = pd.read_csv(exp2_dir / "task2_single_seed_metrics.csv")
    ens = pd.read_csv(exp2_dir / "task2_ensemble_metrics.csv")
    ref_ens_path = exp2_dir / "task2_multiseed_reference_metrics.csv"
    ref_ens = pd.read_csv(ref_ens_path) if ref_ens_path.exists() else pd.DataFrame()

    rho, pval = spearmanr(stab["a05_stability_median"], stab["seed_stability_median"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Panel a: 5-seed vs 0.5 A stability
    ax1.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)
    ax1.scatter(
        stab["a05_stability_median"],
        stab["seed_stability_median"],
        s=72,
        color=TEAL_DARK,
        edgecolor="black",
        linewidth=0.7,
        zorder=4,
    )
    offsets = {
        "pDockQ2": (0.0003, 0.0002),
        "STILL_REM": (0.0004, 0.0003),
        "ipSAE_min": (-0.0006, 0.0012),
        "STILL_v2": (0.0004, 0.0004),
        "neg_min_pAE": (0.0004, 0.0003),
        "ipLock": (0.0004, 0.0003),
        "ipSAE_max": (0.0004, 0.0003),
        "dSASA": (0.0004, 0.0003),
    }
    for _, r in stab.iterrows():
        m = r["method"]
        dx, dy = offsets.get(m, (0.0004, 0.0003))
        ax1.text(r["a05_stability_median"] + dx, r["seed_stability_median"] + dy, m, fontsize=8.5, color="#1F2933")

    ax1.set_xlim(stab["a05_stability_median"].min() - 0.0015, stab["a05_stability_median"].max() + 0.0030)
    ax1.set_ylim(stab["seed_stability_median"].min() - 0.0025, stab["seed_stability_median"].max() + 0.0025)
    ax1.set_xlabel("0.5 Å Perturbation Median Spearman")
    ax1.set_ylabel("Real 5-Seed Median Spearman")
    ax1.set_title(f"a   Real 5-seed vs. 0.5 Å stability (ρ = {rho:.3f}, P = {pval:.3f})", fontweight="bold", loc="center", pad=8)

    # Panel b: single-seed spread vs 5-seed mean ensemble
    methods = ["ipLock", "STILL_REM", "STILL_v2", "ipSAE_max", "ipSAE_min", "ipTM"]
    box_data = [single[single["method"] == m]["AUPRC"].to_numpy(float) for m in methods]
    ax2.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    bp = ax2.boxplot(
        box_data,
        positions=np.arange(len(methods)),
        widths=0.45,
        patch_artist=True,
        medianprops={"color": TEAL_DARK, "linewidth": 1.6},
        boxprops={"facecolor": TEAL_PALE, "edgecolor": TEAL_DARK, "linewidth": 1.1},
        whiskerprops={"color": "#2C3E50", "linewidth": 1.0},
        capprops={"color": "#2C3E50", "linewidth": 1.0},
        flierprops={"marker": "o", "markersize": 5.5, "markeredgecolor": "black", "markerfacecolor": "white"},
    )
    ens_mean = ens[ens["ensemble"] == "mean"].set_index("method")["AUPRC"].to_dict()
    if len(ref_ens) > 0:
        for _, rr in ref_ens[ref_ens["ensemble"] == "mean"].iterrows():
            ens_mean[str(rr["method"])] = float(rr["AUPRC"])
    xs_e, ys_e = [], []
    for i, m in enumerate(methods):
        if m in ens_mean:
            xs_e.append(i)
            ys_e.append(float(ens_mean[m]))
    if xs_e:
        ax2.scatter(xs_e, ys_e, marker="D", s=54, color=CORAL, edgecolor="white", linewidth=0.5, zorder=5, label="5-seed mean ensemble")
    if "STILL_v2" in ens_mean:
        ax2.axhline(float(ens_mean["STILL_v2"]), color=CORAL, linestyle=":", linewidth=1.1, alpha=0.80)

    ax2.set_xticks(np.arange(len(methods)))
    ax2.set_xticklabels(methods, rotation=32, ha="right")
    ax2.set_ylabel("Macro-AUPRC (14 mixed AN targets)")
    ax2.set_title("b   Single-seed spread vs. 5-seed ensembles", fontweight="bold", loc="center", pad=8)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=8.5)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_dir / "FigureS5.svg", bbox_inches="tight")
    fig.savefig(out_dir / "FigureS5.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_s6(exp4_dir: Path, out_dir: Path) -> None:
    df = pd.read_csv(exp4_dir / "task4a_engine_metrics_seed0.csv")
    methods = ["ipLock", "STILL_REM", "ipSAE_max", "ipSAE_min", "ipTM", "ranking_confidence"]
    c1 = df[df["engine"] == "Chai-1_seed0"].set_index("method")
    b2 = df[df["engine"] == "Boltz2_seed0"].set_index("method")

    x = np.arange(len(methods))
    w = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Panel a: AUPRC
    ax1.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    ax1.bar(x - w / 2, [c1.loc[m, "AUPRC"] for m in methods], width=w, color=TEAL_DARK, label="Chai-1 (seed 0)")
    ax1.bar(x + w / 2, [b2.loc[m, "AUPRC"] for m in methods], width=w, color=SLATE, label="Boltz-2 (seed 0)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, rotation=32, ha="right")
    ax1.set_ylabel("Macro-AUPRC")
    ax1.set_title("a   Cross-engine AUPRC (AN, N = 1,232)", fontweight="bold", pad=8)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=8.5)

    # Panel b: Hits@10
    ax2.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    ax2.bar(x - w / 2, [c1.loc[m, "Hits@10"] for m in methods], width=w, color=TEAL_MID, label="Chai-1 (seed 0)")
    ax2.bar(x + w / 2, [b2.loc[m, "Hits@10"] for m in methods], width=w, color=SLATE, label="Boltz-2 (seed 0)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, rotation=32, ha="right")
    ax2.set_ylabel("Total Hits@10 (14 positive targets)")
    ax2.set_title("b   Cross-engine Hits@10 (Chai-1 STILL-REM = 79)", fontweight="bold", pad=8)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=8.5)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_dir / "FigureS6.svg", bbox_inches="tight")
    fig.savefig(out_dir / "FigureS6.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_s7(exp5_dir: Path, out_dir: Path) -> None:
    seeds_path = exp5_dir / "gpu_optional_analysis" / "gpu_boltz_seed_metrics_seeds0to4.csv"
    if not seeds_path.exists():
        seeds_path = exp5_dir / "gpu_boltz_seed_metrics_seeds0to4.csv"
    seeds_df = pd.read_csv(seeds_path)
    master_path = exp5_dir / "results" / "il6r_96_master_table.csv"
    if not master_path.exists():
        master_path = exp5_dir / "il6r_96_master_table.csv"
    master = pd.read_csv(master_path)

    # Compute per-seed iPTM rank within the 35-candidate focus set (1 = highest iPTM)
    seeds_df["rank"] = seeds_df.groupby("seed")["ipTM"].rank(ascending=False, method="min")
    piv = seeds_df.pivot(index="job_id", columns="seed", values="rank").sort_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.9))

    # Panel a: 35-candidate rank trajectories
    ax1.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)
    seeds = [0, 1, 2, 3, 4]
    highlights = [
        ("b1_Prot14", "b1_Prot14 (rank 1–1)", CORAL, "-", 2.0),
        ("b1_Prot1", "b1_Prot1 (rank 2–4)", ORANGE, "-", 1.7),
        ("b1_Prot7", "b1_Prot7 (rank 2–4)", ORANGE, "--", 1.7),
        ("b1_Prot17", "b1_Prot17 (rank 3–5)", CORAL, ":", 1.7),
        ("b2_47", "b2_47 (unstable 4–23)", PURPLE, "-.", 1.7),
        ("b2_29", "b2_29 (weak pos 121 µM)", TEAL_DARK, "-", 1.8),
        ("b2_15", "b2_15 (weak pos 549 µM)", TEAL_MID, "--", 1.8),
    ]
    hl_ids = {h[0] for h in highlights}
    for jid, row in piv.iterrows():
        if jid not in hl_ids:
            ax1.plot(seeds, [row[s] for s in seeds], color="#B8C4CE", linewidth=0.8, alpha=0.45, zorder=1)
    for jid, lbl, col, ls, lw in highlights:
        if jid in piv.index:
            vals = [piv.loc[jid, s] for s in seeds]
            ax1.plot(seeds, vals, color=col, linestyle=ls, linewidth=lw, marker="o", markersize=4.5, label=lbl, zorder=4)

    ax1.invert_yaxis()
    ax1.set_xticks(seeds)
    ax1.set_ylim(36.5, -0.5)
    ax1.set_xlabel("Boltz-2 Diffusion Seed")
    ax1.set_ylabel("iPTM Rank (1 = top of 35)")
    ax1.set_title("a   IL-6R 35-candidate 5-seed rank trajectories", fontweight="bold", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.50, -0.18), ncol=2, frameon=True, framealpha=0.95, fontsize=7.6)

    # Panel b: Batch 2 expression orthogonality
    b2 = master[master["batch"] == "batch2"].copy()
    expr_col = "expressed_bool" if "expressed_bool" in b2.columns else "expressed"
    expr_yes = b2[b2[expr_col] == True]
    expr_no = b2[b2[expr_col] == False]
    joint_pass = b2[(pd.to_numeric(b2["net_q_pH7.4"], errors="coerce") >= 2.0) & (pd.to_numeric(b2["pI"], errors="coerce") >= 8.65)]

    ax2.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)
    ax2.axvspan(b2["pI"].min() - 0.25, 8.65, color="#FDECEC", alpha=0.75, zorder=0)
    ax2.axvline(8.65, color=CORAL, linestyle="--", linewidth=1.4, label="pI = 8.65 floor (0/20 expr left)", zorder=2)
    ax2.scatter(
        expr_no["pI"], expr_no["ipTM"],
        s=46, color=SLATE, edgecolor="#4B5563", linewidth=0.6, alpha=0.85,
        label=f"Not expressed (n={len(expr_no)})", zorder=3,
    )
    ax2.scatter(
        expr_yes["pI"], expr_yes["ipTM"],
        s=58, color=TEAL_DARK, edgecolor="black", linewidth=0.8,
        label=f"Expressed (n={len(expr_yes)})", zorder=4,
    )
    ax2.scatter(
        joint_pass["pI"], joint_pass["ipTM"],
        s=120, facecolors="none", edgecolor=ORANGE, linewidth=1.4,
        label="Joint gate: pI≥8.65 & q≥+2 (9/11 expr)", zorder=5,
    )
    ax2.set_xlim(b2["pI"].min() - 0.25, b2["pI"].max() + 0.25)
    ax2.set_xlabel("Theoretical Isoelectric Point (pI)")
    ax2.set_ylabel("Boltz-2 iPTM")
    ax2.set_title("b   Batch 2 expression orthogonality & physicochemical gates", fontweight="bold", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.18), ncol=2, frameon=True, framealpha=0.95, fontsize=7.6)

    fig.tight_layout(w_pad=2.2)
    fig.subplots_adjust(bottom=0.28)
    fig.savefig(out_dir / "FigureS7.svg", bbox_inches="tight")
    fig.savefig(out_dir / "FigureS7.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    data_dir = script_dir.parent / "02_原始数据"
    parser = argparse.ArgumentParser(description="Generate Paper 3 Supplementary Figures S5–S7 (SVG + PNG).")
    parser.add_argument("--exp2-dir", type=Path, default=data_dir / "03_an_5seed_6160")
    parser.add_argument("--exp4-dir", type=Path, default=data_dir / "04_chai1_cross_engine")
    parser.add_argument("--exp5-dir", type=Path, default=data_dir / "05_il6r_postmortem")
    parser.add_argument("--out-dir", type=Path, default=script_dir)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_s5(args.exp2_dir, args.out_dir)
    plot_s6(args.exp4_dir, args.out_dir)
    plot_s7(args.exp5_dir, args.out_dir)
    print("Generated FigureS5, FigureS6, FigureS7 (.svg and .png) in", args.out_dir)


if __name__ == "__main__":
    main()
