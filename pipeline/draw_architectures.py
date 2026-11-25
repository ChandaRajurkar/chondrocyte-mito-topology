"""
Presentation-quality architecture diagrams (600 dpi).

Clean horizontal-flow engine: each stage is placed left-to-right with a
tracked cursor, and arrows connect exact block edges (no misaligned lines).
Uses a REAL cell image as the input and detailed 3D feature-map blocks.

    python -m pipeline.draw_architectures

Saves to article/figures/: arch_random_forest, arch_cnn, arch_resnet18,
arch_resnet18_tl, arch_vit, arch_resnet_basicblock  (all 600 dpi).
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle, Circle

from . import config as C

OUT_DIRS = [C.ROOT / "output" / "figures"]
DPI = 600
INK = "#22303c"
CONV = "#4C86C6"; CONV_D = "#2E5E8C"          # 3D slab faces
DEEP = "#3F6FA8"; DEEP_D = "#26456a"          # last/grad-cam slab
POOL = "#9AA7B0"; DENSE = "#5CA66B"; INP = "#F4A259"; OUTc = "#E07A7A"
TOK = "#8E7CC3"; TOK_D = "#5f5191"


def _save(fig, filename):
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / filename, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# ---------- shared cell image ----------
def _cell_rgb():
    fs = (sorted(glob.glob(str(C.OUTPUT / "cnn" / "crops" / "TNFa__*.npy")))
          or sorted(glob.glob(str(C.OUTPUT / "cnn" / "crops" / "*.npy"))))
    if not fs:
        return np.zeros((64, 64, 3))
    a = np.load(fs[len(fs) // 2])

    def st(c):
        c = c.copy()
        if c.max() > 0:
            c = np.clip(c / (np.percentile(c, 99.5) + 1e-6), 0, 1)
        return c ** 0.55
    return np.clip(np.stack([st(a[..., 0]), st(a[..., 2]) * 0.4, st(a[..., 1])], -1), 0, 1)


# ---------- primitive drawers (each returns its right x-edge) ----------
def _shadow(ax, x, y, w, h, fc, ec=INK, r=0.03):
    ax.add_patch(FancyBboxPatch((x + 0.05, y - 0.05), w, h, boxstyle=f"round,pad={r}",
                 fc="#0000001a", ec="none", zorder=2))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={r}",
                 fc=fc, ec=ec, lw=1.5, zorder=3))


def box(ax, x, cy, w, h, text, fc, fs=9, tc="white"):
    _shadow(ax, x, cy - h / 2, w, h, fc)
    ax.text(x + w / 2, cy, text, ha="center", va="center", fontsize=fs,
            color=tc, weight="bold", zorder=4)
    return x + w


def slab(ax, x, cy, h, depth, label, sub, w=0.5, color=CONV, dark=CONV_D):
    """3D feature volume: front w x h, extruded by `depth` (∝ channels)."""
    yb = cy - h / 2
    ax.add_patch(Polygon([(x + w, yb), (x + w + depth, yb + depth * .55),
                          (x + w + depth, yb + h + depth * .55), (x + w, yb + h)],
                         closed=True, fc=dark, ec=INK, lw=1, zorder=3))
    ax.add_patch(Polygon([(x, yb + h), (x + depth, yb + h + depth * .55),
                          (x + w + depth, yb + h + depth * .55), (x + w, yb + h)],
                         closed=True, fc=dark, ec=INK, lw=1, alpha=.9, zorder=3))
    ax.add_patch(Rectangle((x, yb), w, h, fc=color, ec=INK, lw=1.2, zorder=4))
    right = x + w + depth
    ax.text((x + right) / 2, yb - 0.28, label, ha="center", va="top",
            fontsize=8.5, weight="bold", color=INK, zorder=5)
    ax.text((x + right) / 2, yb - 0.62, sub, ha="center", va="top",
            fontsize=7.3, color="#456", zorder=5)
    return right


def imgblock(ax, x, cy, size, img, caption):
    iax = ax.inset_axes([x, cy - size / 2, size, size], transform=ax.transData)
    iax.imshow(img); iax.set_xticks([]); iax.set_yticks([])
    for s in iax.spines.values():
        s.set_edgecolor(INP); s.set_linewidth(2.5)
    ax.text(x + size / 2, cy - size / 2 - 0.3, caption, ha="center", va="top",
            fontsize=8, weight="bold", color="#b5651d", zorder=5)
    return x + size


def tokens(ax, x, cy, label):
    """small grid of token squares (for ViT patch tokens)."""
    n, s, gap = 4, 0.16, 0.04
    for i in range(n):
        for j in range(n):
            ax.add_patch(Rectangle((x + j * (s + gap), cy - 0.4 + i * (s + gap)),
                         s, s, fc=TOK, ec=TOK_D, lw=0.6, zorder=4))
    right = x + n * (s + gap)
    ax.text((x + right) / 2, cy - 0.78, label, ha="center", va="top",
            fontsize=8, weight="bold", color=TOK_D, zorder=5)
    return right


def bars(ax, x, cy):
    labs = ["DMSO", "IL13", "TNFa", "H2o2", "bgal"]
    vals = [.12, .10, .13, .18, .47]
    cols = ["#888", "#E84393", "#E84393", "#4C86C6", "#4C86C6"]
    bh = 0.26
    for i, (l, v, c) in enumerate(zip(labs, vals, cols)):
        yy = cy - 0.7 + i * (bh + 0.06)
        ax.add_patch(Rectangle((x, yy), v * 2.6, bh, fc=c, ec=INK, lw=.6, zorder=4))
        ax.text(x - 0.08, yy + bh / 2, l, ha="right", va="center", fontsize=7.2, zorder=5)
    ax.text(x + 0.6, cy + 0.95, "class\nprobabilities", ha="center", fontsize=8,
            weight="bold", color=INK, zorder=5)
    return x + 1.4


def arrow(ax, x0, x1, cy):
    ax.add_patch(FancyArrowPatch((x0 + 0.06, cy), (x1 - 0.02, cy), arrowstyle="-|>",
                 mutation_scale=15, color="#444", lw=1.7, zorder=2))


def draw_output(ax, r_prev, cy, gap=0.85):
    """Draws arrow and class probability bars without any disconnect or cutoff."""
    x_arrow_end = r_prev + gap
    arrow(ax, r_prev, x_arrow_end, cy)
    x_bars = x_arrow_end + 0.72
    bars(ax, x_bars, cy)
    return x_bars + 1.4


def _canvas(w=15, h=5.6):
    fig, ax = plt.subplots(figsize=(w, h)); ax.axis("off")
    ax.set_xlim(0, w); ax.set_ylim(0, h)
    return fig, ax


# ---------- diagrams ----------
def cnn():
    fig, ax = _canvas(18.0, 5.8); cy = 3.0; img = _cell_rgb()
    r = imgblock(ax, 0.4, cy, 2.0, img, "single-cell crop\n3 x 64 x 64 (or 96 px)\n(mito·nucleus·DIC)")
    g = 0.85
    arrow(ax, r, r + g, cy); r = slab(ax, r + g, cy, 2.8, 0.5, "Conv 3→16", "16 x 32 x 32\n(BN + ReLU + Pool)")
    arrow(ax, r, r + g, cy); r = slab(ax, r + g, cy, 2.2, 0.85, "Conv 16→32", "32 x 16 x 16\n(BN + ReLU + Pool)")
    arrow(ax, r, r + g, cy); r = slab(ax, r + g, cy, 2.2, 1.25, "Conv 32→64",
                                      "64 x 16 x 16\n(BN + ReLU, Grad-CAM)", color=DEEP, dark=DEEP_D)
    arrow(ax, r, r + g, cy); r = box(ax, r + g, cy, 1.4, 1.0, "GAP\n→ 64", POOL, fs=8.5)
    arrow(ax, r, r + g, cy); r = box(ax, r + g, cy, 1.6, 1.0, "Dropout(0.3)\nLinear 64→5", DENSE, fs=8)
    draw_output(ax, r, cy, gap=0.85)
    ax.set_title("Compact CNN Probe  ·  ~24 K Parameters  ·  Used for Cropping & Channel Ablation Studies",
                 fontsize=13.5, weight="bold", color=INK)
    _save(fig, "arch_cnn.png")


def resnet(tl=False):
    fig, ax = _canvas(21.5, 6.0); cy = 3.0; img = _cell_rgb()
    r = imgblock(ax, 0.4, cy, 2.0, img, "masked single-cell crop\n3 x 256 x 256 native\n(128 x 128 input)")
    g = 0.75
    arrow(ax, r, r + g, cy); r = box(ax, r + g, cy, 1.5, 1.1, "Conv 7x7/2\n+ MaxPool", POOL, fs=8)
    stages = [("layer1", "2x Block 64", 2.5, 0.55, "64 x 32²", CONV, CONV_D),
              ("layer2", "2x Block 128", 2.1, 0.85, "128 x 16²", CONV, CONV_D),
              ("layer3", "2x Block 256", 1.8, 1.25, "256 x 8²", CONV, CONV_D),
              ("layer4", "2x Block 512", 1.5, 1.75, "512 x 4²\n(Grad-CAM)", DEEP, DEEP_D)]
    for nm, lab, h, d, shp, col, dk in stages:
        arrow(ax, r, r + g, cy)
        r = slab(ax, r + g, cy, h, d, nm, f"{lab}\n{shp}", color=col, dark=dk)
    ax.text(10.0, 0.5, "each layer = 2 residual BasicBlocks "
            "(skip connections — see residual-unit figure)", color="#E08A3C",
            fontsize=8.5, style="italic", weight="bold", ha="center")
    arrow(ax, r, r + g, cy); r = box(ax, r + g, cy, 1.3, 1.0, "GAP\n→ 512", POOL, fs=8)
    arrow(ax, r, r + g, cy); r = box(ax, r + g, cy, 1.5, 1.0, "Linear Head\n512 → 5", DENSE, fs=8)
    draw_output(ax, r, cy, gap=0.75)
    if tl:
        _shadow(ax, 5.2, 5.0, 8.0, 0.72, "#FFE08A", ec="#C9A227")
        ax.text(9.2, 5.36, "★ ImageNet-pretrained backbone → full fine-tune (128 px input)", ha="center",
                va="center", fontsize=9.0, weight="bold", color="#8a6d1a", zorder=4)
    t = ("ResNet18 — ImageNet Transfer Learning  ·  11.18 M params  ·  Masked Crops v2 (128 px input)"
         if tl else "ResNet18 — From Scratch  ·  11.18 M params  ·  (Legacy Baseline)")
    ax.set_title(t, fontsize=13.5, weight="bold", color=INK)
    _save(fig, "arch_resnet18_tl.png" if tl else "arch_resnet18.png")


def vit():
    fig, ax = _canvas(17.5, 5.8); cy = 2.9; img = _cell_rgb()
    r = imgblock(ax, 0.4, cy, 2.0, img, "masked single-cell crop\n3 x 256 x 256 native\n(224 x 224 input)")
    g = 0.85
    arrow(ax, r, r + g, cy); r = box(ax, r + g, cy, 1.6, 1.1, "Patch\nembed 16²", CONV, fs=8.5)
    arrow(ax, r, r + g, cy); r = tokens(ax, r + g, cy, "196 tokens × 768\n+ 1 CLS token")
    arrow(ax, r, r + g, cy); r = box(ax, r + g, cy, 2.6, 1.8,
                                     "Transformer Encoder\n(12 layers, 12 heads\n768-dim, MLP 3072\nLayerNorm + skip)", DEEP, fs=8)
    arrow(ax, r, r + g, cy); r = box(ax, r + g, cy, 1.7, 1.1, "CLS token\n→ Linear 768→5\n+ Softmax", DENSE, fs=8)
    draw_output(ax, r, cy, gap=0.85)
    _shadow(ax, 3.8, 4.95, 8.8, 0.72, "#FFE08A", ec="#C9A227")
    ax.text(8.2, 5.31, "★ ImageNet-pretrained backbone → full fine-tune, class-weighted CE", ha="center", va="center",
            fontsize=9.0, weight="bold", color="#8a6d1a", zorder=4)
    ax.set_title("ViT-B/16 Full Fine-Tune (ImageNet Init)  ·  ~86 M params  ·  Masked Crops v2 (224 px input)",
                 fontsize=13.5, weight="bold", color=INK)
    _save(fig, "arch_vit.png")


def mamba():
    fig, ax = _canvas(17.8, 5.8); cy = 2.9; img = _cell_rgb()
    r = imgblock(ax, 0.4, cy, 2.0, img, "masked single-cell crop\n3 x 256 x 256 native\n(128 x 128 input)")
    g = 0.85
    arrow(ax, r, r + g, cy); r = box(ax, r + g, cy, 1.6, 1.1, "Patch\nembed 8²", CONV, fs=8.5)
    arrow(ax, r, r + g, cy); r = tokens(ax, r + g, cy, "256 tokens × 192\n+ position")
    arrow(ax, r, r + g, cy); r = box(ax, r + g, cy, 2.6, 1.8,
                                     "Mamba Blocks\n× depth (6)\n(bidirectional SSM,\nlinear O(N) time)",
                                     "#8E7CC3", fs=8)
    arrow(ax, r, r + g, cy); r = box(ax, r + g, cy, 1.8, 1.1, "Mean-Pool\nLayerNorm + Drop\nLinear 192→5", DENSE, fs=8)
    draw_output(ax, r, cy, gap=0.85)
    # mamba-block inset (top-left)
    bx, byc = 3.6, 5.05
    box(ax, bx, byc, 1.6, 0.55, "LayerNorm", POOL, fs=7.5)
    arrow(ax, bx + 1.6, bx + 2.1, byc)
    box(ax, bx + 2.1, byc, 2.3, 0.55, "Mamba SSM Block\n(d_state=16, conv=4)", "#8E7CC3", fs=7.2)
    arrow(ax, bx + 4.4, bx + 4.9, byc)
    box(ax, bx + 4.9, byc, 1.5, 0.55, "( + ) residual", DENSE, fs=7.5)
    ax.text(bx + 3.2, 5.58, "one Mamba block (repeated ×6)", ha="center", fontsize=8.5,
            weight="bold", color="#5f5191")
    ax.set_title("Vision-Mamba (Bidirectional State-Space Model, from Scratch)  ·  Masked Crops v2 (128 px input, Patch 8)",
                 fontsize=13.5, weight="bold", color=INK)
    _save(fig, "arch_mamba.png")


def rf():
    fig, ax = _canvas(13.0, 5.4); cy = 2.7
    for i in range(10):
        ax.add_patch(Rectangle((0.6, 1.4 + i * 0.26), 1.3, 0.24,
                     fc=plt.cm.viridis(i / 9), ec="white", lw=.5, zorder=3))
    ax.text(1.25, 1.1, "13 Non-Redundant\nFeatures (MI+RFECV)", ha="center", va="top",
            fontsize=9, weight="bold", color="#b5651d")

    def tree(cx, cyy, s=0.5):
        ax.add_patch(Polygon([(cx, cyy + s), (cx - s, cyy - s), (cx + s, cyy - s)],
                     closed=True, fc=DENSE, ec="#2f6b3a", lw=1.2, zorder=4))
        ax.plot([cx, cx], [cyy - s, cyy - s - 0.22], color="#5a3b22", lw=2, zorder=4)
    txs = [4.0, 5.2, 6.4, 7.6]
    for k, tx in enumerate(txs):
        tree(tx, 3.4); ax.text(tx, 2.6, f"tree {k+1}", ha="center", fontsize=7.5)
    tree(8.8, 3.4)
    ax.text(6.3, 4.5, "500 decision trees (Bayesian Optuna tuned, max_features=0.4)",
            ha="center", fontsize=9, weight="bold", color="#2f6b3a")
    ax.text(8.4, 3.2, ". . .", fontsize=13)
    for tx in txs + [8.8]:
        ax.add_patch(FancyArrowPatch((1.95, cy + 0.2), (tx, 3.0), arrowstyle="-|>",
                     mutation_scale=9, color="#999", lw=.8, connectionstyle="arc3,rad=0.12", zorder=2))
        ax.add_patch(FancyArrowPatch((tx, 2.9), (10.4, cy), arrowstyle="-|>",
                     mutation_scale=9, color="#999", lw=.8, connectionstyle="arc3,rad=-0.1", zorder=2))
    box(ax, 10.4, cy, 1.7, 1.1, "average\nvotes →\nP(class)", CONV, fs=8.5)
    ax.set_title("Random Forest (Tuned + 13 Features)  ·  5-class 0.61 | 3-class 0.69 | Senescence F1 0.88",
                 fontsize=12.5, weight="bold", color=INK)
    _save(fig, "arch_random_forest.png")


def basicblock():
    fig, ax = _canvas(6.5, 8.5)
    box(ax, 2.0, 7.4, 2.4, 0.7, "x  (input)", INP, fs=10)
    box(ax, 2.0, 5.9, 2.4, 0.8, "Conv 3x3 + BN + ReLU", CONV, fs=9)
    box(ax, 2.0, 4.4, 2.4, 0.8, "Conv 3x3 + BN", CONV, fs=9)
    box(ax, 2.0, 3.0, 2.4, 0.7, "( + )  add skip", DENSE, fs=10)
    box(ax, 2.0, 1.7, 2.4, 0.7, "ReLU", POOL, fs=10)
    for y0, y1 in [(7.05, 6.35), (5.5, 4.85), (4.0, 3.4), (2.65, 2.1)]:
        ax.add_patch(FancyArrowPatch((3.2, y0), (3.2, y1), arrowstyle="-|>",
                     mutation_scale=13, color="#444", lw=1.4, zorder=2))
    ax.add_patch(FancyArrowPatch((4.4, 7.4), (4.4, 3.05), arrowstyle="-",
                 color="#E08A3C", lw=2.2, connectionstyle="arc3,rad=0.0", zorder=2))
    ax.add_patch(FancyArrowPatch((4.4, 3.05), (3.25, 3.05), arrowstyle="-|>",
                 mutation_scale=13, color="#E08A3C", lw=2.2, zorder=2))
    ax.add_patch(FancyArrowPatch((3.2, 7.4), (4.4, 7.4), arrowstyle="-",
                 color="#E08A3C", lw=2.2, zorder=2))
    ax.text(4.6, 5.2, "skip\nconnection", color="#E08A3C", fontsize=10, weight="bold")
    ax.set_title("ResNet BasicBlock (residual unit)", fontsize=13, weight="bold", color=INK)
    _save(fig, "arch_resnet_basicblock.png")


def multimodal_fusion():
    """Presentation-quality schematic of Multimodal Late Fusion Ensemble."""
    fig, ax = _canvas(20.0, 9.6)
    img = _cell_rgb()

    # Stream 1: Vision (ViT-B/16) at cy = 7.3
    cy1 = 7.3
    r1 = imgblock(ax, 0.4, cy1, 1.8, img, "legacy single-cell crop\n3 x 112 x 112\n(mito·nuc·overlay)")
    arrow(ax, r1, r1 + 0.8, cy1)
    r1 = box(ax, r1 + 0.8, cy1, 2.7, 1.5, "ViT-B/16 (ImageNet-TL)\n+ Focal Loss\n(12 layers, self-attn)", DEEP, fs=8.5)
    arrow(ax, r1, r1 + 0.8, cy1)
    r1 = box(ax, r1 + 0.8, cy1, 1.8, 1.2, "Softmax Head\n→ P(class | img)", DENSE, fs=8.5)
    _shadow(ax, r1 + 0.4, cy1 - 0.45, 2.4, 0.9, "#FFE08A", ec="#C9A227")
    ax.text(r1 + 1.6, cy1, "Weight: 0.55\n(P_ViT)", ha="center", va="center",
            fontsize=8.5, weight="bold", color="#8a6d1a", zorder=4)
    x_p1 = r1 + 2.8

    # Stream 2: Tabular Random Forest at cy = 4.8
    cy2 = 4.8
    for i in range(7):
        ax.add_patch(Rectangle((0.5, cy2 - 0.7 + i * 0.22), 1.2, 0.18,
                               fc=plt.cm.viridis(i / 6), ec="white", lw=0.4, zorder=3))
    ax.text(1.1, cy2 - 0.85, "13 Non-redundant\nFeatures (MI+RFECV)", ha="center", va="top",
            fontsize=7.5, weight="bold", color="#b5651d")
    r2 = 2.0
    arrow(ax, r2, r2 + 0.9, cy2)
    r2 = box(ax, r2 + 0.9, cy2, 2.7, 1.5, "Bayesian Optuna RF\n(500 Trees, max_f=0.4\nmin_samples_leaf=2)", "#2E7D32", fs=8.5)
    arrow(ax, r2, r2 + 0.8, cy2)
    r2 = box(ax, r2 + 0.8, cy2, 1.8, 1.2, "Ensemble Votes\n→ P(class | feat)", DENSE, fs=8.5)
    _shadow(ax, r2 + 0.4, cy2 - 0.45, 2.4, 0.9, "#C8E6C9", ec="#2E7D32")
    ax.text(r2 + 1.6, cy2, "Weight: 0.30\n(P_RF)", ha="center", va="center",
            fontsize=8.5, weight="bold", color="#1B5E20", zorder=4)
    x_p2 = r2 + 2.8

    # Stream 3: Tabular MLP at cy = 2.2
    cy3 = 2.2
    for i in range(7):
        ax.add_patch(Rectangle((0.5, cy3 - 0.7 + i * 0.22), 1.2, 0.18,
                               fc=plt.cm.plasma(i / 6), ec="white", lw=0.4, zorder=3))
    ax.text(1.1, cy3 - 0.85, "13 Features\n(z-scored tabular)", ha="center", va="top",
            fontsize=7.5, weight="bold", color="#4A148C")
    r3 = 2.0
    arrow(ax, r3, r3 + 0.9, cy3)
    r3 = box(ax, r3 + 0.9, cy3, 2.7, 1.5, "Optuna Tuned MLP\n(128 → 64 → 5, AdamW\nBatchNorm + Dropout)", "#6A1B9A", fs=8.5)
    arrow(ax, r3, r3 + 0.8, cy3)
    r3 = box(ax, r3 + 0.8, cy3, 1.8, 1.2, "Softmax Head\n→ P(class | feat)", DENSE, fs=8.5)
    _shadow(ax, r3 + 0.4, cy3 - 0.45, 2.4, 0.9, "#E1BEE7", ec="#6A1B9A")
    ax.text(r3 + 1.6, cy3, "Weight: 0.15\n(P_MLP)", ha="center", va="center",
            fontsize=8.5, weight="bold", color="#4A148C", zorder=4)
    x_p3 = r3 + 2.8

    # Convergence: Late Fusion Hub at x = 12.0, y = 4.8
    fx, fy, fw, fh = 12.0, 4.8, 2.7, 3.6
    _shadow(ax, fx, fy - fh / 2, fw, fh, "#F3E5F5", ec="#8E24AA", r=0.04)
    ax.text(fx + fw / 2, fy + 1.3, "LATE FUSION\nENSEMBLE", ha="center", va="center",
            fontsize=10, weight="bold", color="#6A1B9A", zorder=5)
    ax.text(fx + fw / 2, fy - 0.1, "P(class) =\n0.55 · P_ViT\n+ 0.30 · P_RF\n+ 0.15 · P_MLP\n\n(Calibrated Soft\nVoting)",
            ha="center", va="center", fontsize=8.5, color=INK, zorder=5)

    # Connecting arrows to late fusion hub
    ax.add_patch(FancyArrowPatch((x_p1, cy1), (fx, fy + 0.9), arrowstyle="-|>",
                 mutation_scale=14, color="#8a6d1a", lw=2.0, connectionstyle="arc3,rad=-0.15", zorder=3))
    ax.add_patch(FancyArrowPatch((x_p2, cy2), (fx, fy), arrowstyle="-|>",
                 mutation_scale=14, color="#2E7D32", lw=2.0, zorder=3))
    ax.add_patch(FancyArrowPatch((x_p3, cy3), (fx, fy - 0.9), arrowstyle="-|>",
                 mutation_scale=14, color="#6A1B9A", lw=2.0, connectionstyle="arc3,rad=0.15", zorder=3))

    # Output Arrow & Prediction Bars
    out_x = fx + fw
    draw_output(ax, out_x, fy, gap=0.85)

    # Result Badge at top right
    _shadow(ax, 15.2, 7.15, 3.4, 1.9, "#E8F5E9", ec="#2E7D32")
    ax.text(16.9, 8.45, "★ PROJECT HIGHEST", ha="center", fontsize=9.5, weight="bold", color="#1B5E20", zorder=5)
    ax.text(16.9, 7.65, "5-Class Acc: 0.728\n5-Class F1: 0.720\n3-Class Acc: 0.782\nSenescence F1: 0.97",
            ha="center", fontsize=8.2, color="#1B5E20", zorder=5)

    ax.set_title("Multimodal Late-Fusion Architecture  ·  Vision Transformer (55%) + Optuna RF (30%) + Optuna MLP (15%)  ·  5-Class: 0.73 | 3-Class: 0.78",
                 fontsize=13.5, weight="bold", color=INK)
    _save(fig, "arch_multimodal_fusion.png")


def gnn():
    """Presentation-quality schematic of MitoGAT (PyG) Graph Neural Network."""
    fig, ax = _canvas(21.5, 6.2); cy = 3.0

    # 1. Skeleton Graph formulation
    gx, gy = 0.8, cy
    ax.plot([gx, gx + 0.9, gx + 1.8], [gy - 0.6, gy + 0.5, gy - 0.4], color="#334155", lw=2.2, zorder=3)
    ax.plot([gx + 0.9, gx + 0.9], [gy + 0.5, gy - 0.8], color="#334155", lw=2.2, zorder=3)
    ax.plot([gx + 0.9, gx + 1.6], [gy - 0.8, gy - 0.9], color="#334155", lw=2.2, zorder=3)
    for nx, ny, c in [(gx, gy - 0.6, "#BE123C"), (gx + 0.9, gy + 0.5, "#0284C7"),
                     (gx + 1.8, gy - 0.4, "#BE123C"), (gx + 0.9, gy - 0.8, "#0284C7"),
                     (gx + 1.6, gy - 0.9, "#BE123C")]:
        ax.add_patch(Circle((nx, ny), 0.16, fc=c, ec=INK, lw=1.2, zorder=4))
    ax.text(gx + 0.9, cy - 1.4, "Mitochondrial Skeleton\nGraph G = (V, E, W)\n(skan / NetworkX)",
            ha="center", va="top", fontsize=8, weight="bold", color=INK)

    # Clean direct connection from skeleton graph to feature box
    arrow(ax, gx + 1.8, 3.4, cy)

    # 2. Node & Edge Features
    r = box(ax, 3.4, cy, 2.2, 1.6, "Node Features (d=4)\n[deg, intensity, leaf, junc]\nEdge Attr (d=1)\n[branch length μm]", "#F4A259", fs=7.5)

    g = 0.85
    arrow(ax, r, r + g, cy)
    r = box(ax, r + g, cy, 2.3, 1.8, "GATConv Layer 1\nMulti-Head Attn (4 heads)\nOutput: 128-dim\n+ ELU + Dropout(0.3)", "#7C3AED", fs=7.8)

    arrow(ax, r, r + g, cy)
    r = box(ax, r + g, cy, 2.3, 1.8, "GATConv Layer 2\nMulti-Head Attn (4 heads)\nOutput: 128-dim\n+ ELU", "#9333EA", fs=7.8)

    arrow(ax, r, r + g, cy)
    r = box(ax, r + g, cy, 1.9, 1.4, "Global Pooling\n(Mean || Max Concat)\nOutput: 256-dim", POOL, fs=7.8)

    arrow(ax, r, r + g, cy)
    r = box(ax, r + g, cy, 1.8, 1.4, "MLP Head\nLinear 256→64→5\n+ ELU + Softmax", DENSE, fs=7.8)

    draw_output(ax, r, cy, gap=0.85)

    # Callout badge for performance gain
    _shadow(ax, 4.8, 4.95, 11.6, 0.75, "#FAF5FF", ec="#7C3AED")
    ax.text(10.6, 5.32, "★ GAT Accuracy: 0.479 (5-class), 0.584 (3-class)  ·  +5.5% over Handcrafted Graph RF (0.424)",
            ha="center", va="center", fontsize=8.8, weight="bold", color="#5B21B6", zorder=5)

    ax.set_title("MitoGAT (Graph Attention Network)  ·  PyTorch Geometric  ·  End-to-End Graph Reasoning on Skeletons",
                 fontsize=13.5, weight="bold", color=INK)
    _save(fig, "arch_gnn.png")


def composite_s3():
    """Builds the unified 4-panel Supplementary Figure S3 (a, b, c, d) at 600 dpi."""
    from PIL import Image, ImageDraw, ImageFont
    primary_dir = OUT_DIRS[0]
    files = [
        ("a", primary_dir / "arch_vit.png"),
        ("b", primary_dir / "arch_resnet18_tl.png"),
        ("c", primary_dir / "arch_mamba.png"),
        ("d", primary_dir / "arch_cnn.png"),
    ]
    images = []
    for label, path in files:
        if not path.exists():
            return
        images.append((label, Image.open(path).convert("RGBA")))

    max_w = max(im.size[0] for _, im in images)
    v_gap = 120

    padded = []
    for label, im in images:
        w, h = im.size
        new_im = Image.new("RGBA", (max_w, h), (255, 255, 255, 255))
        x_offset = (max_w - w) // 2
        new_im.paste(im, (x_offset, 0), im)
        draw = ImageDraw.Draw(new_im)
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 130)
        except Exception:
            font = ImageFont.load_default()
        draw.text((60, 40), f"({label})", fill=(34, 48, 60, 255), font=font)
        padded.append(new_im)

    total_h = sum(im.size[1] for im in padded) + v_gap * (len(padded) - 1) + 100
    composite = Image.new("RGBA", (max_w, total_h), (255, 255, 255, 255))
    curr_y = 50
    for im in padded:
        composite.paste(im, (0, curr_y), im)
        curr_y += im.size[1] + v_gap

    for d in OUT_DIRS:
        composite.save(d / "arch_s3_composite.png", dpi=(DPI, DPI))


def main():
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
    rf(); cnn(); resnet(False); resnet(True); vit(); mamba(); basicblock()
    multimodal_fusion()
    gnn()
    composite_s3()
    print(f"Saved 600-dpi diagrams to {OUT_DIRS}")


if __name__ == "__main__":
    main()
