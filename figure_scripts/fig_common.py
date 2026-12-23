import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent / "02_原始数据"
WORK = SCRIPT_DIR
FIG = SCRIPT_DIR
FIG.mkdir(parents=True, exist_ok=True)

INK = "#1F2937"
TEAL = "#1B9C9A"
TEAL_DARK = "#0E6B6D"
ORANGE = "#DE9654"
CORAL = "#E46F61"
PURPLE = "#7B6FB5"
BLUE = "#3D7FB6"
GOLD = "#D9A441"
GREEN = "#4C9F70"
GREY = "#7F8792"
LIGHT = "#E7ECEF"

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.edgecolor": "#D5D9DE",
    "axes.linewidth": 0.7,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

METHOD_LABEL = {
    "ipLock": "ipLock",
    "STILL_v1": "STILL v1.0",
    "STILL_v2": "STILL v2.0",
    "ipSAE_min": r"ipSAE$_{\mathrm{min}}$",
    "ipSAE_max": r"ipSAE$_{\mathrm{max}}$",
    "neg_min_pAE": "neg_min_pAE",
    "neg_pAE_interaction": "neg_pAE interaction",
    "ipTM": "ipTM",
    "ranking_confidence": "ranking_confidence",
    "pDockQ2": "pDockQ2",
    "pDockQ": "pDockQ",
    "interface_pLDDT": "interface pLDDT",
    "binder_pLDDT": "binder pLDDT",
    "dSASA": "dSASA",
    "interface_contacts_8A": "interface contacts 8 Å",
    "interface_hbonds": "interface hbonds",
    "neg_clash_count": "neg_clash_count",
    "confidence_score": "confidence_score",
    "Random": "Random",
    "PyRosetta_ddG": "PyRosetta_ddG",
    "PyRosetta_SC": "PyRosetta_SC",
}

SHORT_LABEL = {
    "ipLock": "ipLock",
    "STILL_v1": "STILL v1",
    "STILL_v2": "STILL v2",
    "ipSAE_min": "ipSAE_min",
    "ipSAE_max": "ipSAE_max",
    "neg_min_pAE": "neg_min_pAE",
    "neg_pAE_interaction": "neg_pAE int.",
    "ipTM": "ipTM",
    "ranking_confidence": "rank_conf",
    "pDockQ2": "pDockQ2",
    "pDockQ": "pDockQ",
    "interface_pLDDT": "iface pLDDT",
    "binder_pLDDT": "binder pLDDT",
    "dSASA": "dSASA",
    "interface_contacts_8A": "contacts 8Å",
    "interface_hbonds": "iface hbonds",
    "neg_clash_count": "neg_clash",
    "confidence_score": "conf_score",
    "Random": "Random",
    "PyRosetta_ddG": "PyRosetta",
    "PyRosetta_SC": "PyRosetta SC",
}

METHOD_COLOR = {
    "ipLock": TEAL,
    "STILL_v1": GREY,
    "STILL_v2": CORAL,
    "ipSAE_min": "#4C78A8",
    "ipSAE_max": "#F58518",
    "neg_min_pAE": "#E45756",
    "neg_pAE_interaction": "#72B7B2",
    "ipTM": "#54A24B",
    "ranking_confidence": "#B279A2",
    "pDockQ2": "#9D755D",
    "pDockQ": "#BAB0AC",
    "interface_pLDDT": "#8C6D31",
    "binder_pLDDT": "#79706E",
    "dSASA": "#B5A642",
    "interface_contacts_8A": "#EECA3B",
    "interface_hbonds": "#FF9DA6",
    "neg_clash_count": "#9C755F",
    "confidence_score": "#B07AA1",
    "Random": "#B0B0B0",
    "PyRosetta_ddG": "#E45756",
    "PyRosetta_SC": "#D37295",
}


def load(name):
    return pd.read_csv(ROOT / name)


def label(method):
    return METHOD_LABEL.get(method, method)


def short(method):
    return SHORT_LABEL.get(method, method)


def save(fig, name):
    path = FIG / name
    fig.savefig(path, format="svg", bbox_inches="tight")
    fig.savefig(FIG / Path(name).with_suffix(".png").name, dpi=300,
                format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def title(fig, text, y=0.975):
    fig.text(0.5, y, text, ha="center", va="top", fontsize=20, fontweight="bold", color=INK)


def panel_label(fig, letter, x, y):
    fig.text(x, y, letter, fontsize=17, fontweight="bold", va="top", ha="left", color=INK)


def clean_axes(ax, grid=True):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(True, color="#E8ECEF", lw=0.6, zorder=0)
        ax.set_axisbelow(True)


def order_by(df, metric="AUPRC", ascending=False):
    return df.sort_values(metric, ascending=ascending)["method"].tolist()


FOCAL15 = [
    "ipLock", "ipSAE_min", "ipSAE_max", "neg_min_pAE", "neg_pAE_interaction",
    "ipTM", "ranking_confidence", "pDockQ2", "pDockQ", "interface_pLDDT",
    "binder_pLDDT", "dSASA", "interface_contacts_8A", "interface_hbonds",
    "neg_clash_count",
]

# The 15-method display set used by the reference figures.  The same 15
# methods are requested by the user for the 1:1 layout, but their values are
# recomputed from the current zip data.
REF15 = [
    "ipLock", "neg_min_pAE", "ipTM", "ranking_confidence", "ipSAE_min",
    "ipSAE_max", "pDockQ2", "STILL_v1", "STILL_v2", "PyRosetta_ddG",
    "dSASA", "interface_hbonds", "PyRosetta_SC", "neg_pAE_interaction",
    "Random",
]

REF9 = [
    "ipLock", "neg_min_pAE", "ipTM", "ranking_confidence", "ipSAE_min",
    "ipSAE_max", "pDockQ2", "PyRosetta_ddG", "dSASA",
]

# Labels exactly as they appear in the reference figures.
REF_LABEL = {
    "ipLock": "ipLock",
    "neg_min_pAE": "neg_min_pAE",
    "ipTM": "ipTM",
    "ranking_confidence": "ranking_confidence",
    "ipSAE_min": "ipSAE_min",
    "ipSAE_max": "ipSAE_max",
    "pDockQ2": "pDockQ2",
    "STILL_v1": "STILL v1.0",
    "STILL_v2": "STILL v2.0",
    "PyRosetta_ddG": "PyRosetta_ddG",
    "dSASA": "dSASA",
    "interface_hbonds": "interface_hbonds",
    "PyRosetta_SC": "interface_SC",
    "neg_pAE_interaction": "neg_min_pAE_interaction",
    "Random": "Random",
}


def ref_label(method):
    return REF_LABEL.get(method, short(method))

FULL13 = [
    "ipLock", "ipSAE_min", "ipSAE_max", "neg_min_pAE", "neg_pAE_interaction",
    "pDockQ2", "pDockQ", "interface_pLDDT", "binder_pLDDT", "dSASA",
    "interface_contacts_8A", "interface_hbonds", "neg_clash_count",
]
