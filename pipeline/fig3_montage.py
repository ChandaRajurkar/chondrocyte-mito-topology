#!/usr/bin/env python3
"""Generate Figure 3: Segmentation Montage (2-column × 5-row).

Column 1: Original confocal composite overlay (c1-3.tif)
Column 2: QC overlay — same style as the earlier fig1_segmentation_montage
          (red=mito, blue=nucleus, green=cell boundary, yellow=nuc boundary)

Rows: DMSO, IL13, TNFa, H2o2, bgal
Output: output/figures/fig3_segmentation_montage.png  (1000 DPI, white background)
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

# Nice condition labels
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


def _pick_representative_field(cond):
    """Choose the middle QC overlay PNG (same logic as old fig1)."""
    qc_dir = C.QC_DIR / cond
    pngs = sorted(qc_dir.glob("*.png"))
    return pngs[len(pngs) // 2] if pngs else None


def _get_overlay_image(cond, field_name):
    """Load the raw confocal composite overlay (c1-3.tif) for this field."""
    field_dir = C.ROOT / cond / field_name
    overlays = list(field_dir.glob("*_c1-3.tif"))
    if overlays:
        return np.array(Image.open(overlays[0]))
    return None


def main():
    n_cond = len(CONDITIONS)
    
    # Collect images
    qc_imgs = []
    overlay_imgs = []
    for cond in CONDITIONS:
        qc_path = _pick_representative_field(cond)
        qc_img = mpimg.imread(qc_path) if qc_path else None
        qc_imgs.append(qc_img)
        
        field_name = qc_path.stem if qc_path else ""
        overlay_img = _get_overlay_image(cond, field_name)
        overlay_imgs.append(overlay_img)
    
    # Create figure: 2 rows × 5 columns
    fig, axes = plt.subplots(
        2, n_cond,
        figsize=(20, 8.5),
        facecolor="white",
    )
    
    for j, cond in enumerate(CONDITIONS):
        group = CONDITION_GROUP[cond]
        label_color = GROUP_COLORS[group]
        
        # Row 0: Original overlay
        ax_orig = axes[0, j]
        if overlay_imgs[j] is not None:
            ax_orig.imshow(overlay_imgs[j])
        ax_orig.set_xticks([])
        ax_orig.set_yticks([])
        ax_orig.set_title(
            COND_LABELS[cond],
            fontsize=13, fontweight="bold",
            color=label_color,
            pad=10,
        )
        
        # Row 1: QC overlay
        ax_qc = axes[1, j]
        if qc_imgs[j] is not None:
            ax_qc.imshow(qc_imgs[j])
        ax_qc.set_xticks([])
        ax_qc.set_yticks([])
        
        # Add scale bar on the last column, bottom panel
        if j == n_cond - 1 and qc_imgs[j] is not None:
            h, w = qc_imgs[j].shape[:2]
            bar_px = 50  # approximate 5 µm scale bar
            ax_qc.plot(
                [w - bar_px - 15, w - 15],
                [h - 15, h - 15],
                color="white", linewidth=3,
            )
            ax_qc.text(
                w - bar_px / 2 - 15, h - 25,
                "5 µm", color="white", fontsize=9,
                ha="center", va="bottom", fontweight="bold",
            )
            
    # Row labels on the left
    axes[0, 0].set_ylabel(
        "A. Original Confocal Overlay\n(Mito + Hoechst + DIC)",
        fontsize=12, fontweight="bold", color="black", labelpad=12,
    )
    axes[1, 0].set_ylabel(
        "B. Multi-Organelle Segmentation\n(Magenta=Cell, Green=Mito, Yellow=Nucleus)",
        fontsize=12, fontweight="bold", color="black", labelpad=12,
    )
    
    # Remove all spines for clean look
    for ax_row in axes:
        for ax in ax_row:
            for spine in ax.spines.values():
                spine.set_visible(False)
    
    plt.tight_layout(h_pad=1.0, w_pad=0.8)
    
    out_path = OUT / "fig3_segmentation_montage.png"
    fig.savefig(out_path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"✓ Saved {out_path}  (600 DPI)")
    
    # Verify
    img = Image.open(out_path)
    print(f"  Size: {img.size[0]}×{img.size[1]} px, DPI: {img.info.get('dpi')}")


if __name__ == "__main__":
    main()
