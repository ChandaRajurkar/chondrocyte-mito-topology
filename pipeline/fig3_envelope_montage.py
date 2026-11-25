#!/usr/bin/env python3
"""
Generate Figure 3 Alternative: Envelope Segmentation Montage (2-column x 5-row).
Uses the new envelope segmentation overlays from output/qc_overlays_envelope/
Column 1: Original confocal overlay (c1-3.tif)
Column 2: 3-Zone Compartment Overlay (Magenta=Cell, Green=Mito Envelope, Yellow=Nucleus)
Saved at 300 DPI as output/figures/fig3_envelope_montage.png.
"""
import sys, os, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from pathlib import Path
from PIL import Image

from pipeline import config as C

CONDITIONS = C.CONDITIONS
CONDITION_GROUP = C.CONDITION_GROUP
OUT = C.OUTPUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
ENV_DIR = C.OUTPUT / "qc_overlays_envelope"

COND_LABELS = {
    "DMSO": "DMSO\n(Control)",
    "IL13": "IL-13 (50 ng/mL)\n(Inflammation)",
    "TNFa": "TNF-α (10 ng/mL)\n(Inflammation)",
    "H2o2": "H₂O₂ (50 µM)\n(Senescence)",
    "bgal": "SA-β-gal Positive\n(Senescence Confirmed)",
}

GROUP_COLORS = {
    "control": "#2b8a3e",
    "inflammation": "#e67700",
    "senescence": "#c92a2a",
}

# Preferred representative fields (using Snap-1670 for DMSO matching user selection)
REPR_FIELDS = {
    "DMSO": "Snap-1670-Image Export-06",
    "IL13": "Snap-1798-Image Export-30",
    "TNFa": "Snap-1721-Image Export-26",
    "H2o2": "Snap-1668-Image Export-27",
    "bgal": "Snap-1787-Image Export-30",
}

def main():
    n_cond = len(CONDITIONS)
    
    # 2 rows x 5 columns layout:
    # Row 0: Original Confocal Composite Overlays across 5 conditions
    # Row 1: 3-Compartment Envelope Segmentation Overlays on original overlay background
    fig, axes = plt.subplots(2, n_cond, figsize=(20, 8.5), facecolor="white")
    
    for j, cond in enumerate(CONDITIONS):
        fname = REPR_FIELDS[cond]
        field_dir = C.ROOT / cond / fname
        
        # Row 0: Original overlay (c1-3.tif)
        orig_tifs = list(field_dir.glob("*_c1-3.tif"))
        orig_img = Image.open(orig_tifs[0])
        
        # Row 1: Envelope segmentation overlay (on original overlay background)
        env_path = ENV_DIR / cond / f"{fname}.png"
        env_img = Image.open(env_path)
        
        # Plot Row 0 (Original)
        ax_orig = axes[0, j]
        ax_orig.imshow(orig_img)
        ax_orig.set_xticks([]); ax_orig.set_yticks([])
        ax_orig.set_title(COND_LABELS[cond], fontsize=13, fontweight="bold",
                          color=GROUP_COLORS[CONDITION_GROUP[cond]], pad=10)
        
        # Plot Row 1 (Segmentation)
        ax_env = axes[1, j]
        ax_env.imshow(env_img)
        ax_env.set_xticks([]); ax_env.set_yticks([])
        
        # Add 5 µm scale bar on the last column, bottom panel
        if j == n_cond - 1:
            h, w = np.array(env_img).shape[:2]
            bar_px = 50  # ~5 µm
            ax_env.plot([w - bar_px - 15, w - 15], [h - 15, h - 15], color="white", linewidth=3)
            ax_env.text(w - bar_px / 2 - 15, h - 25, "5 µm", color="white", fontsize=9,
                        ha="center", va="bottom", fontweight="bold")
            
    # Row titles on the left
    axes[0, 0].set_ylabel("A. Original Confocal Overlay\n(Mito + Hoechst + DIC)",
                          fontsize=12, fontweight="bold", color="black", labelpad=12)
    axes[1, 0].set_ylabel("B. Multi-Organelle Segmentation\n(Magenta=Cell, Green=Mito, Yellow=Nuc)",
                          fontsize=12, fontweight="bold", color="black", labelpad=12)
    
    for ax_row in axes:
        for ax in ax_row:
            for spine in ax.spines.values():
                spine.set_visible(False)
                
    plt.tight_layout(h_pad=1.0, w_pad=0.8)
    out_path = OUT / "fig3_envelope_montage.png"
    fig.savefig(out_path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"✓ Saved 2x5 envelope montage {out_path} (600 DPI)")

if __name__ == "__main__":
    main()

