import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from fig_common import *

COHORT_DISPLAY = {
    "AN": "Anthropic",
    "PB": "ProteinBase",
    "CAO": "Cao et al.",
    "WATSON": "Watson et al.",
    "BENNETT": "Bennett et al.",
}

S2_METHOD_DISPLAY = {
    "STILL_v1": "STILL v1.0",
    "STILL_v2": "STILL v2.0",
    "neg_min_pAE": "minimum PAE",
    "neg_pAE_interaction": "negative PAE interaction",
    "ranking_confidence": "ranking confidence",
    "interface_pLDDT": "interface pLDDT",
    "binder_pLDDT": "binder pLDDT",
    "interface_contacts_8A": "interface contacts (8 Å)",
    "interface_hbonds": "interface H-bonds",
    "neg_clash_count": "negative clash",
    "confidence_score": "confidence score",
}

S2_TARGET_DISPLAY = {
    "SARS_CoV2_RBD": "SARS-CoV-2 RBD",
    "SARS_CoV": "SARS-CoV",
}

def s2_method_label(method):
    return S2_METHOD_DISPLAY.get(method, short(method))

# The original S2 tight-cropped canvas is 2740 x 1928 px at 300 dpi.  Long
# reader-facing cohort|target labels are wrapped at the pipe; this preserves
# the original canvas height by padding the tight bbox with white space.
S2_CONTENT_HEIGHT_IN = 6.228611111111112

def wrap_target_label(label):
    return label.replace("|", "|\n", 1) if len(label) > 23 else label

ab = load("08_ablations_and_diagnostics/iplock_ablation_and_sensitivity.csv")
rob = load("08_ablations_and_diagnostics/scale_law_4a_robustness_per_target.csv")
bridge = load("08_ablations_and_diagnostics/still_v1_to_v2_causal_bridge.csv")
m6 = load("08_ablations_and_diagnostics/still_v2_m6_nbb_ablation.csv")
audit = load("10_reproducibility_and_audit/baseline_audit_evidence/baselines_v1_v2_metric_diffs.csv")

def save2(fig, stem, pdf=False):
    fig.savefig(FIG / f"{stem}.svg", format="svg", bbox_inches="tight")
    fig.savefig(WORK / f"{stem}.png", dpi=300, format="png", bbox_inches="tight", facecolor="white")
    if pdf:
        fig.savefig(FIG / f"{stem}.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)

# S1: component ablations
fig = plt.figure(figsize=(10, 7.2), dpi=250)
d = ab[ab.block_id == "dev_static|static|full|ALL5|label_binary"].copy()
keep = ["single_S_harm", "single_S_hot", "single_S_spec_PAE8", "single_S_spec_PAE5",
        "pair_S_harm_S_hot", "pair_S_harm_S_spec", "pair_S_hot_S_spec", "all3_eps0.05"]
d = d[d.variant.isin(keep)].drop_duplicates("variant").set_index("variant").loc[keep].reset_index()
labels = ["S_harm", "S_hot", "S_spec (8 Å)", "S_spec (5 Å)", "S_harm+S_hot", "S_harm+S_spec",
          "S_hot+S_spec", "ipLock (all three)"]
colors = ["#9AA6AF", "#DE9654", "#3D7FB6", "#7B6FB5", "#4C9F70", "#D9A441", "#E46F61", TEAL]
ax1 = fig.add_axes([0.07, 0.56, 0.37, 0.34])
ax2 = fig.add_axes([0.55, 0.56, 0.37, 0.34])
ax1.bar(range(len(d)), d["AUPRC"], color=colors, alpha=0.9)
ax2.bar(range(len(d)), d["Hits@10"], color=colors, alpha=0.9)
for ax, col, title_txt in [(ax1, "AUPRC", "Macro-AUPRC"), (ax2, "Hits@10", "Hits@10")]:
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels(labels, rotation=50, ha="right", fontsize=7.2)
    ax.set_title(title_txt, fontsize=10.5, pad=6)
    clean_axes(ax)
    for i, v in enumerate(d[col]):
        ax.text(i, v + (0.008 if col == "AUPRC" else 2), f"{v:.3f}" if col == "AUPRC" else f"{v:.0f}",
                ha="center", fontsize=6.4)
ax1.set_ylim(0.40, 0.49)
ax2.set_ylim(140, 164)
fig.text(0.07, 0.96, "ipLock component ablations (development static)", fontsize=12.0, fontweight="bold")
save2(fig, "FigureS1")

# S2: per-target 4A Spearman heat map
fig = plt.figure(figsize=(10, 7.2), dpi=250)
p = rob.copy()
p["group"] = (
    p["cohort"].map(COHORT_DISPLAY).fillna(p["cohort"]).astype(str)
    + "|" + p["target"].map(S2_TARGET_DISPLAY).fillna(p["target"]).astype(str)
)
methods = p.method.unique().tolist()
targets = p.group.unique().tolist()
mat = p.pivot_table(index="method", columns="group", values="spearman_static_4a", aggfunc="mean").reindex(index=methods, columns=targets)
ax = fig.add_axes([0.18, 0.22, 0.78, 0.66])
im = ax.imshow(mat.values, aspect="auto", cmap="viridis", vmin=0.2, vmax=1.0, interpolation="nearest")
ax.set_yticks(range(len(methods)))
ax.set_yticklabels([s2_method_label(m) for m in methods], fontsize=7.6)
ax.set_xticks(range(len(targets)))
ax.set_xticklabels([wrap_target_label(t) for t in targets],
                   rotation=90, fontsize=5.9, linespacing=1.0)
ax.set_xticks(np.arange(-0.5, len(targets), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(methods), 1), minor=True)
ax.grid(which="minor", color="white", lw=0.25, alpha=0.4)
ax.tick_params(which="both", length=0)
for i, m in enumerate(methods):
    if m == "ipLock":
        ax.get_yticklabels()[i].set_color(TEAL_DARK)
        ax.get_yticklabels()[i].set_fontweight("bold")
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cb.set_label("Spearman (static vs 0.5 Å)", fontsize=8.0)
fig.text(0.18, 0.92, "Per-target 0.5 Å score stability (21 methods × 46 target groups)", fontsize=12.0, fontweight="bold")
fig.canvas.draw()
tight = fig.get_tightbbox(fig.canvas.get_renderer())
extra = S2_CONTENT_HEIGHT_IN - tight.height
if extra > 0:
    fig.add_artist(plt.Rectangle(
        (tight.x0 / fig.get_figwidth(), (tight.y0 - extra) / fig.get_figheight()),
        tight.width / fig.get_figwidth(), extra / fig.get_figheight(),
        transform=fig.transFigure, facecolor="white", edgecolor="none",
        linewidth=0, zorder=-10,
    ))
save2(fig, "FigureS2", pdf=True)

# S3: weight sweep and M6/nbb ablation
fig = plt.figure(figsize=(10, 7.2), dpi=250)
ax1 = fig.add_axes([0.08, 0.52, 0.38, 0.34])
ax2 = fig.add_axes([0.56, 0.52, 0.38, 0.34])
sw = bridge[(bridge.slice == "ALL_EXTERNAL") & (bridge.variant.str.startswith("linear_w"))].copy()
sw["w"] = sw["w"].astype(float)
sw = sw.sort_values("w")
ax1.plot(sw["w"], sw["Hits@10"], marker="o", color=TEAL, lw=1.6, ms=4)
ax1.set_xlabel("fixed physical weight w")
ax1.set_ylabel("All external Hits@10")
ax1.set_title("Linear weight sweep", fontsize=10.5, pad=5)
clean_axes(ax1)
for _, r in sw.iterrows():
    ax1.text(r["w"], r["Hits@10"] + 0.5, f"{int(r['Hits@10'])}", ha="center", fontsize=6.0)
ax1.set_ylim(82, 100)

dev = m6[m6.block_id == "dev_static|static|full|ALL5|label_binary"].copy()
dev = dev[dev.variant.isin(["STILL_v2", "STILL_v2_noM6", "STILL_v2_noNbb", "STILL_v2_noM6_noNbb"])].drop_duplicates("variant")
order = ["STILL_v2", "STILL_v2_noM6", "STILL_v2_noNbb", "STILL_v2_noM6_noNbb"]
dev = dev.set_index("variant").loc[order].reset_index()
ax2.bar(np.arange(len(dev)), dev["Hits@10"], color=[TEAL, "#9AA6AF", "#9AA6AF", "#C9D0D5"], width=0.6)
ax2.set_xticks(np.arange(len(dev)))
ax2.set_xticklabels(["v2", "no electrostatic\nterm", "no backbone-\nclash term",
                     "no electrostatic or\nbackbone-clash term"], fontsize=7.2)
ax2.set_ylabel("Development static Hits@10")
ax2.set_title("electrostatic and backbone-clash ablation", fontsize=10.5, pad=5)
ax2.set_ylim(138, 152)
clean_axes(ax2)
for i, v in enumerate(dev["Hits@10"]):
    ax2.text(i, v + 0.4, f"{v:.0f}", ha="center", fontsize=7.0)
fig.text(0.08, 0.96, "STILL v2 sensitivity", fontsize=12.0, fontweight="bold")
save2(fig, "FigureS3", pdf=True)

# S4: baseline audit
fig = plt.figure(figsize=(10, 7.2), dpi=250)
ax1 = fig.add_axes([0.08, 0.53, 0.38, 0.34])
ax2 = fig.add_axes([0.56, 0.53, 0.38, 0.34])
ad = audit.copy()
ad = ad[(ad.AUPRC_v1.notna()) & (ad.AUPRC_v2.notna())]
ax1.scatter(ad["AUPRC_v1"], ad["AUPRC_v2"], s=8, color=TEAL, alpha=0.35, linewidths=0)
ax1.plot([0, 0.6], [0, 0.6], ls="--", color="#B7C0C8", lw=0.8)
ax1.set_xlim(0, 0.6)
ax1.set_ylim(0, 0.6)
ax1.set_xlabel("AUPRC (uncorrected)")
ax1.set_ylabel("AUPRC (harmonized tie-aware)")
ax1.set_title("Baseline recomputation", fontsize=10.5, pad=5)
clean_axes(ax1)
ad["dH"] = ad["d_Hits_at_k"]
ax2.hist(ad["d_AUPRC"].dropna(), bins=40, color=TEAL, alpha=0.75)
ax2.axvline(0, color=CORAL, ls="--", lw=1.0)
ax2.set_xlabel("ΔAUPRC (harmonized − uncorrected)")
ax2.set_ylabel("Method × cohort × k comparisons")
ax2.set_title("Tie-aware recomputation", fontsize=10.5, pad=5)
clean_axes(ax2)
fig.text(0.08, 0.96, "Baseline audit and tie-aware recomputation", fontsize=12.0, fontweight="bold")
save2(fig, "FigureS4")

print("saved SI figures")
