#!/usr/bin/env python3
"""Generate Figure 1: Wet Lab Experimental Workflow Diagram.
Publication-quality BioRender-style schematic showing the experimental
pipeline from cell culture to dataset collection.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# ── colours ──
C_BG      = "#FFFFFF"
C_TITLE   = "#1a1a2e"
C_CTRL    = "#4CAF50"   # green for control
C_INFLAM  = "#2196F3"   # blue for inflammation
C_SENES   = "#FF5722"   # red-orange for senescence
C_BGAL    = "#9C27B0"   # purple for SA-β-gal confirmed
C_STAIN   = "#00897B"   # teal for staining
C_MICRO   = "#455A64"   # dark grey for microscope
C_DATA    = "#FF9800"   # amber for dataset
C_LIGHT   = "#F5F5F5"   # light fill
C_ARROW   = "#37474F"

def draw_box(ax, x, y, w, h, text, color, fontsize=8, alpha=0.15,
             text_color=None, bold=False, subtext=None):
    """Draw a rounded box with text."""
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                         boxstyle="round,pad=0.08",
                         facecolor=color, edgecolor=color,
                         alpha=alpha, linewidth=1.5, zorder=2)
    ax.add_patch(box)
    # Border
    border = FancyBboxPatch((x - w/2, y - h/2), w, h,
                            boxstyle="round,pad=0.08",
                            facecolor="none", edgecolor=color,
                            linewidth=1.8, zorder=3)
    ax.add_patch(border)
    tc = text_color if text_color else color
    weight = "bold" if bold else "normal"
    if subtext:
        ax.text(x, y + 0.03, text, ha="center", va="center",
                fontsize=fontsize, color=tc, fontweight=weight, zorder=4)
        ax.text(x, y - 0.05, subtext, ha="center", va="center",
                fontsize=fontsize - 2, color=tc, style="italic", zorder=4, alpha=0.8)
    else:
        ax.text(x, y, text, ha="center", va="center",
                fontsize=fontsize, color=tc, fontweight=weight, zorder=4)

def draw_arrow(ax, x1, y1, x2, y2, color=C_ARROW):
    """Draw an arrow between two points."""
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=1.5, connectionstyle="arc3,rad=0"),
                zorder=1)

def draw_curved_arrow(ax, x1, y1, x2, y2, color=C_ARROW, rad=0.2):
    """Draw a curved arrow."""
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=1.5, connectionstyle=f"arc3,rad={rad}"),
                zorder=1)

# ── figure setup ──
fig, ax = plt.subplots(1, 1, figsize=(20, 10), dpi=1000)
ax.set_xlim(-0.05, 1.05)
ax.set_ylim(-0.05, 1.05)
ax.set_aspect("equal")
ax.axis("off")
fig.patch.set_facecolor(C_BG)
ax.set_facecolor(C_BG)

# ── Title ──
ax.text(0.5, 0.98, "Figure 1. Experimental Workflow: From Cell Culture to Dataset Collection",
        ha="center", va="top", fontsize=14, fontweight="bold", color=C_TITLE)

# ── Stage labels at top ──
stages = [
    (0.08, "① Cell Culture"),
    (0.28, "② Treatment Conditions"),
    (0.52, "③ Staining"),
    (0.72, "④ Confocal Imaging"),
    (0.92, "⑤ Dataset"),
]
for sx, label in stages:
    ax.text(sx, 0.93, label, ha="center", va="center", fontsize=9,
            fontweight="bold", color=C_TITLE, style="italic",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#E8EAF6",
                      edgecolor="#5C6BC0", alpha=0.5))

# ── Stage 1: Cell Culture ──
draw_box(ax, 0.08, 0.60, 0.12, 0.22, "", C_MICRO, alpha=0.08)
ax.text(0.08, 0.68, "Human\nChondrocytes", ha="center", va="center",
        fontsize=9, fontweight="bold", color=C_MICRO)
ax.text(0.08, 0.56, "DMEM + 10% FBS\n37°C, 5% CO₂\n1×10⁵ cells/well\nGlass-bottom dish",
        ha="center", va="center", fontsize=6.5, color=C_MICRO, style="italic")
ax.text(0.08, 0.49, "24 h pre-culture", ha="center", va="center",
        fontsize=6, color=C_MICRO, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#ECEFF1", edgecolor=C_MICRO, alpha=0.5))

# ── Arrows from culture to treatments ──
treatment_ys = [0.78, 0.66, 0.54, 0.42, 0.28]
for ty in treatment_ys:
    draw_arrow(ax, 0.14, 0.60, 0.19, ty)

# ── Stage 2: Treatment Conditions ──
treatments = [
    ("DMSO\n(Vehicle)", "Control", C_CTRL, 0.78, None),
    ("IL-13\n50 ng/mL, 48 h", "Inflammation", C_INFLAM, 0.66, None),
    ("TNF-α\n10 ng/mL, 24 h", "Inflammation", C_INFLAM, 0.54, None),
    ("H₂O₂\n50 µM, 3 h\n+ 24 h recovery", "Senescence", C_SENES, 0.42, None),
    ("SA-β-gal\nStaining", "Senescence\nConfirmed", C_BGAL, 0.28, None),
]

for text, group, color, ypos, _ in treatments:
    draw_box(ax, 0.28, ypos, 0.14, 0.10, "", color, alpha=0.12)
    ax.text(0.24, ypos, text, ha="center", va="center",
            fontsize=6.5, color=color, fontweight="bold")
    ax.text(0.34, ypos, group, ha="center", va="center",
            fontsize=6, color=color, style="italic", alpha=0.7)

# SA-β-gal branch arrow from H₂O₂
draw_curved_arrow(ax, 0.28, 0.37, 0.28, 0.33, color=C_BGAL, rad=0.3)
ax.text(0.215, 0.35, "β-gal\nassay", ha="center", va="center",
        fontsize=5.5, color=C_BGAL, style="italic",
        bbox=dict(boxstyle="round,pad=0.1", facecolor="#F3E5F5", edgecolor=C_BGAL, alpha=0.5))

# ── Arrows from treatments to staining ──
for ty in treatment_ys:
    draw_arrow(ax, 0.35, ty, 0.42, 0.60)

# ── Stage 3: Staining ──
draw_box(ax, 0.52, 0.60, 0.16, 0.28, "", C_STAIN, alpha=0.08)
ax.text(0.52, 0.71, "Dual Fluorescent\nStaining", ha="center", va="center",
        fontsize=9, fontweight="bold", color=C_STAIN)

stains = [
    ("PKMito Red FM", "Mitochondria", "561 nm ex", "#E53935"),
    ("Hoechst 33342", "Nuclei", "405 nm ex", "#1565C0"),
    ("DIC", "Brightfield", "transmitted", "#616161"),
]
for i, (name, target, spec, col) in enumerate(stains):
    yy = 0.62 - i * 0.065
    ax.text(0.46, yy, "●", ha="center", va="center", fontsize=10, color=col)
    ax.text(0.49, yy, f"{name}", ha="left", va="center",
            fontsize=7, color=col, fontweight="bold")
    ax.text(0.49, yy - 0.02, f"  ({target}, {spec})", ha="left", va="center",
            fontsize=5.5, color=col, alpha=0.7)

ax.text(0.52, 0.48, "Fix (10-15 min)\n+ PBS wash", ha="center", va="center",
        fontsize=6, color=C_STAIN, style="italic")

# ── Arrow staining to imaging ──
draw_arrow(ax, 0.60, 0.60, 0.63, 0.60)

# ── Stage 4: Confocal Imaging ──
draw_box(ax, 0.72, 0.60, 0.14, 0.28, "", C_MICRO, alpha=0.08)
ax.text(0.72, 0.72, "Zeiss LSM 980\nAiryscan 2", ha="center", va="center",
        fontsize=9, fontweight="bold", color=C_MICRO)
ax.text(0.72, 0.64, "Plan-Apo 63×/1.4 Oil\nMultiphoton fast SR\nAiryscan 3D processing",
        ha="center", va="center", fontsize=6.5, color=C_MICRO, style="italic")

# 4 channels
channels = [
    ("Mito (Red)", "#E53935"),
    ("Nucleus (Blue)", "#1565C0"),
    ("DIC", "#616161"),
    ("Overlay", "#4A148C"),
]
for i, (ch, col) in enumerate(channels):
    xx = 0.66 + i * 0.04
    ax.text(xx, 0.53, "■", ha="center", va="center", fontsize=8, color=col)
    ax.text(xx, 0.50, ch, ha="center", va="center", fontsize=4.5,
            color=col, rotation=45)

ax.text(0.72, 0.48, "4 channels\nper field", ha="center", va="center",
        fontsize=6, color=C_MICRO, fontweight="bold")

# ── Arrow imaging to dataset ──
draw_arrow(ax, 0.79, 0.60, 0.84, 0.60)

# ── Stage 5: Dataset ──
draw_box(ax, 0.92, 0.60, 0.14, 0.32, "", C_DATA, alpha=0.08)
ax.text(0.92, 0.74, "Dataset", ha="center", va="center",
        fontsize=10, fontweight="bold", color=C_DATA)

dataset_lines = [
    ("50 fields × 5 conditions", 0.68),
    ("= 250 total fields", 0.65),
    ("→ 248 analysed", 0.61),
    ("(2 IL-13 excluded:", 0.58),
    ("missing nuclear ch.)", 0.55),
    ("", 0.52),
    ("1,055 single cells", 0.50),
]
for text, yy in dataset_lines:
    wt = "bold" if "1,055" in text or "248" in text else "normal"
    fs = 7.5 if "1,055" in text else 6.5
    ax.text(0.92, yy, text, ha="center", va="center",
            fontsize=fs, color=C_DATA, fontweight=wt)

# ── Per-condition cell counts ──
counts = [
    ("DMSO: 266", C_CTRL),
    ("IL-13: 176", C_INFLAM),
    ("TNF-α: 218", C_INFLAM),
    ("H₂O₂: 170", C_SENES),
    ("SA-β-gal: 225", C_BGAL),
]
for i, (txt, col) in enumerate(counts):
    ax.text(0.92, 0.38 - i * 0.04, txt, ha="center", va="center",
            fontsize=6, color=col, fontweight="bold")

# ── Legend ──
legend_y = 0.08
legend_items = [
    ("Control", C_CTRL),
    ("Inflammation", C_INFLAM),
    ("Senescence", C_SENES),
    ("Senescence (SA-β-gal confirmed)", C_BGAL),
]
for i, (label, color) in enumerate(legend_items):
    xx = 0.22 + i * 0.20
    ax.add_patch(FancyBboxPatch((xx - 0.02, legend_y - 0.015), 0.04, 0.03,
                                boxstyle="round,pad=0.005",
                                facecolor=color, edgecolor=color, alpha=0.3))
    ax.text(xx + 0.04, legend_y, label, ha="left", va="center",
            fontsize=7, color=color, fontweight="bold")

# ── n=1 caveat ──
ax.text(0.5, 0.03, "n = 1 biological replicate (single donor) — proof-of-concept study",
        ha="center", va="center", fontsize=7, color="#B71C1C", style="italic",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFEBEE", edgecolor="#EF9A9A", alpha=0.7))

plt.tight_layout(pad=0.5)
out = "output/figures/fig1_wetlab_workflow.png"
plt.savefig(out, dpi=600, bbox_inches="tight",
            facecolor=C_BG, edgecolor="none")
plt.close()
print(f"✓ Saved {out}")
