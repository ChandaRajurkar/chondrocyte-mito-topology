#!/usr/bin/env python3
"""Generate Enhanced Segmentation Montage (Figure 3 in renumbered manuscript / Fig 2).
5 conditions (rows) x 4 columns:
  Col 1: Original Confocal Composite (Overlay c1-3)
  Col 2: Nuclear Channel (Hoechst) + Nuclear Segmentation Contours (Yellow)
  Col 3: Mitochondrial Channel (PK Mito Red) + Mitochondrial Segmentation Contours (Cyan)
  Col 4: Full Multi-Organelle Segmentation Overlay (Cell=Green, Nucleus=Yellow, Mito=Cyan)

Rendered at high resolution (1000 DPI) on a clean white background.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import tifffile
from PIL import Image
from skimage import measure, morphology

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output" / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Best representative fields for each condition
REPRESENTATIVE_FIELDS = {
    "DMSO": "Snap-1669-Image Export-05",
    "IL13": "Snap-1634-Image Export-17",
    "TNFa": "Snap-1699-Image Export-04",
    "H2o2": "Snap-1655-Image Export-14",
    "bgal": "Snap-1781-Image Export-24",
}

CONDITION_LABELS = {
    "DMSO": ("DMSO", "Control", "#2E7D32"),
    "IL13": ("IL-13 (50 ng/mL)", "Inflammation", "#1565C0"),
    "TNFa": ("TNF-α (10 ng/mL)", "Inflammation", "#0277BD"),
    "H2o2": ("H₂O₂ (50 µM)", "Senescence", "#D84315"),
    "bgal": ("SA-β-gal Positive", "Senescence (Confirmed)", "#6A1B9A"),
}

# Colors
C_NUC = "#FFEB3B"   # Yellow
C_MITO = "#00E5FF"  # Cyan
C_CELL = "#00E676"  # Green

def load_data_for_field(cond, field_name):
    img_dir = ROOT / cond / field_name
    mask_dir = ROOT / "output" / "masks" / cond / field_name

    c_overlay = tifffile.imread(str(list(img_dir.glob("*_c1-3.tif"))[0]))
    c_mito = tifffile.imread(str(list(img_dir.glob("*_c1.tif"))[0]))
    c_dic = tifffile.imread(str(list(img_dir.glob("*_c2.tif"))[0]))
    c_nuc = tifffile.imread(str(list(img_dir.glob("*_c3.tif"))[0]))

    cell_m = np.array(Image.open(mask_dir / "cell_mask.png"))
    if cell_m.ndim == 3:
        cell_m = cell_m[:, :, 0]
    nuc_m = np.array(Image.open(mask_dir / "nucleus_mask.png"))
    if nuc_m.ndim == 3:
        nuc_m = nuc_m[:, :, 0]
    mito_m = np.array(Image.open(mask_dir / "mito_mask.png"))
    if mito_m.ndim == 3:
        mito_m = mito_m[:, :, 0]

    return {
        "overlay": c_overlay,
        "mito": c_mito,
        "dic": c_dic,
        "nuc": c_nuc,
        "cell_mask": cell_m,
        "nuc_mask": nuc_m,
        "mito_mask": mito_m,
    }

def get_binary_contours(mask):
    """Find contours for a binary or labeled mask."""
    bin_mask = (mask > 0).astype(float)
    return measure.find_contours(bin_mask, 0.5)

def get_label_contours(mask):
    """Find individual contours for each cell label."""
    contours = []
    labels = np.unique(mask)
    labels = labels[labels > 0]
    for lbl in labels:
        bin_sub = (mask == lbl).astype(float)
        cnts = measure.find_contours(bin_sub, 0.5)
        contours.extend(cnts)
    return contours

def draw_enhanced_montage(save_paths):
    conditions = ["DMSO", "IL13", "TNFa", "H2o2", "bgal"]
    nrows = len(conditions)
    ncols = 4

    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 17), dpi=1000)
    plt.subplots_adjust(wspace=0.03, hspace=0.08, left=0.10, right=0.98, top=0.94, bottom=0.05)
    fig.patch.set_facecolor("#FFFFFF")

    col_titles = [
        "A. Raw Confocal Overlay\n(Mito + Hoechst + DIC)",
        "B. Nuclear Channel & Mask\n(Hoechst 33342 + Yellow Contour)",
        "C. Mitochondrial Channel & Mask\n(PK Mito Red + Cyan Mask)",
        "D. Multi-Organelle Segmentation\n(Cell=Green, Nuc=Yellow, Mito=Cyan)",
    ]

    for col_idx, title in enumerate(col_titles):
        axes[0, col_idx].set_title(title, fontsize=10, fontweight="bold", pad=12, color="#1A237E")

    for row_idx, cond in enumerate(conditions):
        field_name = REPRESENTATIVE_FIELDS[cond]
        data = load_data_for_field(cond, field_name)
        cond_name, group_name, group_col = CONDITION_LABELS[cond]

        # ── Col 1: Raw overlay ──
        ax1 = axes[row_idx, 0]
        ax1.imshow(data["overlay"])
        ax1.set_xticks([]); ax1.set_yticks([])
        # Row label
        ax1.set_ylabel(f"{cond_name}\n({group_name})", fontsize=10, fontweight="bold",
                       color=group_col, labelpad=10, multialignment="center")

        # ── Col 2: Nuclear channel + Yellow contours ──
        ax2 = axes[row_idx, 1]
        ax2.imshow(data["nuc"])
        nuc_contours = get_label_contours(data["nuc_mask"])
        for cnt in nuc_contours:
            ax2.plot(cnt[:, 1], cnt[:, 0], color=C_NUC, linewidth=1.2)
        ax2.set_xticks([]); ax2.set_yticks([])

        # ── Col 3: Mito channel + Cyan contours / subtle overlay ──
        ax3 = axes[row_idx, 2]
        # Show mito channel
        ax3.imshow(data["mito"])
        # Mito mask as a translucent cyan overlay for fine filaments
        mito_bin = data["mito_mask"] > 0
        mito_overlay = np.zeros((*mito_bin.shape, 4), dtype=float)
        mito_overlay[mito_bin] = [0.0, 0.9, 1.0, 0.45] # cyan overlay
        ax3.imshow(mito_overlay)
        # Add fine contours for mito clusters
        mito_contours = measure.find_contours(mito_bin.astype(float), 0.5)
        for cnt in mito_contours:
            if len(cnt) > 8: # skip tiny speck contours
                ax3.plot(cnt[:, 1], cnt[:, 0], color="#E0F7FA", linewidth=0.5, alpha=0.8)
        ax3.set_xticks([]); ax3.set_yticks([])

        # ── Col 4: Full Multi-Organelle Overlay ──
        ax4 = axes[row_idx, 3]
        # Background: composite overlay
        ax4.imshow(data["overlay"])
        # Mito translucent tint
        ax4.imshow(mito_overlay)
        # Nucleus contours (yellow)
        for cnt in nuc_contours:
            ax4.plot(cnt[:, 1], cnt[:, 0], color=C_NUC, linewidth=1.4)
        # Cell boundary contours (green)
        cell_contours = get_label_contours(data["cell_mask"])
        for cnt in cell_contours:
            ax4.plot(cnt[:, 1], cnt[:, 0], color=C_CELL, linewidth=1.6)
        ax4.set_xticks([]); ax4.set_yticks([])

        # Add scale bar on bottom right panel (row 4, col 3)
        if row_idx == nrows - 1 and col_idx == ncols - 1:
            # 50 pixels scale bar (~3.8 µm if 0.076 µm/px)
            sb_len = 65
            sb_y = 485
            sb_x = 485 - sb_len
            ax4.plot([sb_x, sb_x + sb_len], [sb_y, sb_y], color="white", linewidth=3.5)
            ax4.text(sb_x + sb_len / 2, sb_y - 8, "5 µm", color="white",
                     fontsize=8, fontweight="bold", ha="center")

    # Legend at bottom
    legend_elements = [
        Patch(facecolor="none", edgecolor=C_CELL, linewidth=2, label="Segmented Cell Boundary (Marker-controlled Watershed)"),
        Patch(facecolor="none", edgecolor=C_NUC, linewidth=2, label="Nuclear Envelope (Otsu + Morphological Filtering)"),
        Patch(facecolor=C_MITO, edgecolor="#00B0FF", alpha=0.6, label="Mitochondrial Network Mask (Adaptive Top-Hat + Triangle)"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=3,
               fontsize=9, frameon=True, facecolor="#F8F9FA", edgecolor="#CFD8DC")

    for p in save_paths:
        fig.savefig(p, dpi=1000, bbox_inches="tight", facecolor="#FFFFFF")
        print(f"✓ Saved {p}")
    plt.close(fig)

if __name__ == "__main__":
    p1 = OUTPUT / "fig2_enhanced_montage.png"
    p2 = OUTPUT / "fig2_segmentation_montage.png"
    p3 = OUTPUT / "fig3_segmentation_montage.png"
    draw_enhanced_montage([p1, p2, p3])
