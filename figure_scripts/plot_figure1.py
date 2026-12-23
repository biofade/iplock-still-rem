"""Paper 3 Figure 1 — Exact-Canvas Conceptual Masterpiece (100% Preserved Artwork + Crisp Typo Fixes)."""
import os, sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from style_nsc import PAL, init_ref_canvas, patch_text, mask_rect, save_figure

REF_PATH = os.path.join(BASE, "assets", "ref", "paper3 figure1.jpeg")
OUT_DIR  = os.path.join(BASE, "figures")

def main():
    fig, ax_bg = init_ref_canvas(REF_PATH, fig_w=10.5)

    # Preserve 100% of the conceptual schematic artwork verbatim!
    # Cleanly patch ONLY the ~6 tiny garbled AI typo words with crisp enlarged vector text.
    patch_text(ax_bg, 0.035, 0.562, 0.105, 0.588, "96-candidate\nSPR assays", fontsize=8.4, weight="bold", color=PAL["charcoal"])
    patch_text(ax_bg, 0.172, 0.562, 0.228, 0.588, "Crystal\nribbons", fontsize=8.8, weight="bold", color=PAL["charcoal"])
    patch_text(ax_bg, 0.225, 0.598, 0.325, 0.642, "Top-k head\nenrichment\n& hit recovery", fontsize=8.6, weight="bold", color=PAL["charcoal"])
    patch_text(ax_bg, 0.902, 0.696, 0.972, 0.738, "Interface\nhydrogen\nbonds", fontsize=8.6, weight="bold", color=PAL["charcoal"], ha="left")
    patch_text(ax_bg, 0.254, 0.205, 0.322, 0.230, "Thermal\nBoltzmann", fontsize=8.6, weight="bold", color=PAL["charcoal"], ha="left")
    patch_text(ax_bg, 0.578, 0.388, 0.654, 0.412, "Asymmetric\nCDR3 loop", fontsize=8.6, weight="bold", color=PAL["charcoal"], ha="right")
    # Correct the preserved raster phrase "96-well SPR" to the 96-candidate campaign wording.
    mask_rect(ax_bg, 0.043, 0.6555, 0.207, 0.6665, color="white", zorder=2)
    ax_bg.text(0.127, 0.661, "96-candidate SPR, binding assays,", ha="center", va="center",
               fontsize=8.8, color=PAL["charcoal"], family="Arial", zorder=5)

    save_figure(fig, OUT_DIR, "Figure1", dpi=300, tight=False)

if __name__ == "__main__":
    main()
