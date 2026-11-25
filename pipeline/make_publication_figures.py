"""
Publication Figure Generator & Composite Assembler.

Assembles all manuscript main figures into clean, panelled (A, B, C...)
high-resolution composites saved directly to output/figures/.

Figures generated:
  - fig1_workflow_architecture.png : High-impact pipeline schematic & system architecture
  - fig2_segmentation_montage.png    : Multi-channel segmentation montage across 5 conditions
  - fig3_phenotype_heatmap.png      : Z-scored 72-feature heatmap with hierarchical clustering
  - fig4_graph_topology.png         : Graph topology panel (components, small-world, efficiency, scatter, effect sizes)
  - fig5_spatial_mitonuc.png         : Spatial mito-nucleus relationship features panel
  - fig6_multimodal_ablation.png    : Multi-modal feature ablation bar chart + fusion confusion matrix
  - fig7_unsupervised_landscape.png : Unsupervised UMAP embedding + centroid distance matrix
  - fig8_explainability_shap.png    : SHAP summary beeswarm + per-class importance
  - fig9_model_benchmarks.png       : Model benchmark comparison, confusion matrix, senescence score validation

Run:
    python -m pipeline.make_publication_figures
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image
from pathlib import Path
import warnings

from . import config as C

warnings.filterwarnings("ignore")

OUT = C.OUTPUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Set global publication formatting
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 11
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.titlesize'] = 13


def add_panel_label(ax, label, x=-0.05, y=1.05):
    """Add bold panel label (A, B, C...) to an axis."""
    ax.text(x, y, label, transform=ax.transAxes, fontsize=14, fontweight='bold',
            va='top', ha='right')


# ==============================================================================
# FIGURE 1: System Architecture & Workflow Diagram
# ==============================================================================
def create_fig1_workflow():
    """Create publication-grade pipeline architecture & workflow diagram."""
    fig = plt.figure(figsize=(14, 10), dpi=600)
    ax = fig.add_subplot(111)
    ax.axis('off')

    # Color palette
    c_in = '#E3F2FD'
    c_seg = '#FFF3E0'
    c_feat = '#E8F5E9'
    c_ai = '#F3E5F5'
    c_out = '#FFEBEE'
    border_col = '#333333'

    # Box 1: Input Data
    rect1 = patches.FancyBboxPatch((0.02, 0.65), 0.26, 0.30, boxstyle="round,pad=0.02",
                                  facecolor=c_in, edgecolor=border_col, linewidth=1.5)
    ax.add_patch(rect1)
    ax.text(0.15, 0.91, "1. LSM 980 Airyscan Imaging", fontsize=11, fontweight='bold', ha='center')
    ax.text(0.15, 0.85, "• 5 Conditions: DMSO, IL-13, TNF-α, H₂O₂, bgal\n• 4 Channels per Field:\n  - Red: PK Mito Red (Mitochondria)\n  - Blue: Hoechst 33342 (Nucleus)\n  - Gray: DIC Brightfield (Cell Body)\n  - Overlay Composite\n• 248 Fields, 1,055 Single Cells",
            fontsize=8.5, ha='center', va='top')

    # Box 2: Deterministic Segmentation
    rect2 = patches.FancyBboxPatch((0.36, 0.65), 0.26, 0.30, boxstyle="round,pad=0.02",
                                  facecolor=c_seg, edgecolor=border_col, linewidth=1.5)
    ax.add_patch(rect2)
    ax.text(0.49, 0.91, "2. Single-Cell Segmentation", fontsize=11, fontweight='bold', ha='center')
    ax.text(0.49, 0.85, "• Nucleus: Otsu + Distance Watershed\n• Mito: Top-Hat + Li Thresholding\n• Whole Cell: Nucleus-seeded Watershed\n  over DIC texture + mito intensity\n• Fully Deterministic (No pre-trained bias)\n• Validated vs Cellpose (r = 0.93-0.99)",
            fontsize=8.5, ha='center', va='top')

    # Arrow 1 -> 2
    ax.annotate('', xy=(0.35, 0.80), xytext=(0.29, 0.80),
                arrowprops=dict(arrowstyle="->", lw=2, color='#555555'))

    # Box 3: 72 Feature Extraction & Graph Theory
    rect3 = patches.FancyBboxPatch((0.70, 0.65), 0.28, 0.30, boxstyle="round,pad=0.02",
                                  facecolor=c_feat, edgecolor=border_col, linewidth=1.5)
    ax.add_patch(rect3)
    ax.text(0.84, 0.91, "3. Feature Engineering (72-Dim)", fontsize=11, fontweight='bold', ha='center')
    ax.text(0.84, 0.85, "• Nuclear Morphometry & GLCM (16)\n• Whole-Cell Morphometry & DIC (12)\n• Mito Mass & Branching (13)\n• 🆕 Graph Topology (16):\n  Skeleton → NetworkX Graph (σ, efficiency)\n• 🆕 Spatial Mito-Nucleus (8):\n  Perinuclear density & centroid distance",
            fontsize=8.5, ha='center', va='top')

    # Arrow 2 -> 3
    ax.annotate('', xy=(0.69, 0.80), xytext=(0.63, 0.80),
                arrowprops=dict(arrowstyle="->", lw=2, color='#555555'))

    # Arrow 3 Down -> AI Models
    ax.annotate('', xy=(0.50, 0.58), xytext=(0.84, 0.64),
                arrowprops=dict(arrowstyle="->", lw=2, color='#555555', connectionstyle="arc3,rad=0.3"))

    # Box 4: AI Modelling & Deep Learning Architecture
    rect4 = patches.FancyBboxPatch((0.02, 0.15), 0.96, 0.40, boxstyle="round,pad=0.02",
                                  facecolor=c_ai, edgecolor=border_col, linewidth=1.5)
    ax.add_patch(rect4)
    ax.text(0.50, 0.51, "4. Multi-Model AI Framework & Deep Learning Evaluation", fontsize=12, fontweight='bold', ha='center')

    # Sub-box 4A: Interpretable ML (RF & MLP)
    sbox_a = patches.FancyBboxPatch((0.03, 0.18), 0.22, 0.28, boxstyle="round,pad=0.01",
                                     facecolor='#FFFFFF', edgecolor='#AB47BC', linewidth=1)
    ax.add_patch(sbox_a)
    ax.text(0.14, 0.43, "A. Interpretable ML & SHAP", fontsize=8.5, fontweight='bold', ha='center', color='#7B1FA2')
    ax.text(0.14, 0.38, "• MI & RFECV (65 → 13 Feats)\n• Bayesian Optuna Tuning\n• Field-Grouped CV (0.61 acc)\n• TreeSHAP Attribution:\n  Mito area, LCC, perinuc", fontsize=7.5, ha='center', va='top')

    # Sub-box 4B: Deep Vision & Transformers
    sbox_b = patches.FancyBboxPatch((0.27, 0.18), 0.22, 0.28, boxstyle="round,pad=0.01",
                                     facecolor='#FFFFFF', edgecolor='#1E88E5', linewidth=1)
    ax.add_patch(sbox_b)
    ax.text(0.38, 0.43, "B. Pixel Deep Nets & ViT", fontsize=8.5, fontweight='bold', ha='center', color='#1565C0')
    ax.text(0.38, 0.38, "• Nucleus-anchored crops\n• ViT-B/16 TL + Focal Loss\n  (0.71 5-class acc, 0.97 F1)\n• Vision-Mamba State-Space (0.65)\n• Compact CNN + Grad-CAM", fontsize=7.5, ha='center', va='top')

    # Sub-box 4C: Graph Neural Networks
    sbox_c = patches.FancyBboxPatch((0.51, 0.18), 0.22, 0.28, boxstyle="round,pad=0.01",
                                     facecolor='#FFFFFF', edgecolor='#00897B', linewidth=1)
    ax.add_patch(sbox_c)
    ax.text(0.62, 0.43, "C. Graph Neural Networks", fontsize=8.5, fontweight='bold', ha='center', color='#00695C')
    ax.text(0.62, 0.38, "• PyTorch Geometric (PyG)\n• 1,018 skeleton graphs G(V,E)\n• MitoGAT (Multi-Head Attn)\n  (0.48 5-class, 0.58 3-class)\n• GraphSAGE & GCN models", fontsize=7.5, ha='center', va='top')

    # Sub-box 4D: Multimodal Late Fusion
    sbox_d = patches.FancyBboxPatch((0.75, 0.18), 0.22, 0.28, boxstyle="round,pad=0.01",
                                     facecolor='#FFFFFF', edgecolor='#D81B60', linewidth=1)
    ax.add_patch(sbox_d)
    ax.text(0.86, 0.43, "D. Multimodal Late Fusion", fontsize=8.5, fontweight='bold', ha='center', color='#AD1457')
    ax.text(0.86, 0.38, "• Fusion: 55% ViT + 30% RF + 15% MLP\n• ★ 5-Class Accuracy: 0.73\n• ★ 3-Class Accuracy: 0.78\n• Senescence F1: 0.97\n• Field-grouped validation", fontsize=7.5, ha='center', va='top')

    # Box 5: Biological Outcomes (Bottom)
    rect5 = patches.FancyBboxPatch((0.02, 0.01), 0.96, 0.10, boxstyle="round,pad=0.01",
                                  facecolor=c_out, edgecolor=border_col, linewidth=1.5)
    ax.add_patch(rect5)
    ax.text(0.50, 0.08, "5. Key Biological Outcomes & Discovery", fontsize=10.5, fontweight='bold', ha='center', color='#C62828')
    ax.text(0.50, 0.04, "1. Senescence is a 'Topological Catastrophe' (2.4× fragmentation, 41% small-world loss, 52% efficiency loss)\n2. Inflammation vs Senescence move mitochondria in OPPOSITE directions (Hyper-connected TNF-α vs Fragmented bgal)\n3. SA-β-gal validated senescence score (AUC 0.805) reveals single-cell heterogeneity in H₂O₂ (27% converted)",
            fontsize=8.5, ha='center', va='top')

    # Title
    ax.text(0.50, 0.98, "Figure 1. End-to-End Single-Cell Imaging Analysis Pipeline & AI Architecture",
            fontsize=13, fontweight='bold', ha='center')

    plt.tight_layout()
    fig.savefig(OUT / "fig1_workflow_architecture.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {OUT / 'fig1_workflow_architecture.png'}")


# ==============================================================================
# FIGURE 4: Graph Topology Panel (Col 1: A, B, C; Col 2: D compact + E with ALL 24 features)
# ==============================================================================
def create_fig4_graph_topology():
    """Assemble Figure 4 natively at 600 DPI with 2-column layout and all 24 features in E."""
    csv_path = C.resolve_data(C.FEATURE_DIR / "single_cell_features.csv", "single_cell_features.csv")
    if not csv_path.exists():
        print(f"[skip] {csv_path} not found for Figure 4")
        return

    df = pd.read_csv(csv_path)

    fig = plt.figure(figsize=(15, 14), dpi=600)
    # Height ratios: Row 1 = A/D (compact D), Row 2 = B/E_top, Row 3 = C/E_bottom
    gs = gridspec.GridSpec(3, 2, figure=fig, width_ratios=[1.0, 1.35], height_ratios=[0.8, 1.0, 1.2],
                           wspace=0.35, hspace=0.38)

    cond_order = C.CONDITIONS
    colors = {"DMSO": "#4CAF50", "IL13": "#2196F3", "TNFa": "#FF5722",
              "H2o2": "#FF9800", "bgal": "#9C27B0"}

    # --------------------------------------------------------------------------
    # Panel A: Disconnected Components (Col 1, Row 1)
    # --------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    col_a = "graph_n_components"
    data_a = [df.loc[df["condition"] == c, col_a].dropna().values for c in cond_order]
    parts_a = ax_a.violinplot(data_a, showmeans=True, showmedians=False)
    for j, body in enumerate(parts_a["bodies"]):
        body.set_facecolor(colors[cond_order[j]])
        body.set_alpha(0.7)
    parts_a["cmeans"].set_color("black")
    parts_a["cbars"].set_color("#888888")
    parts_a["cmins"].set_color("#888888")
    parts_a["cmaxes"].set_color("#888888")

    ax_a.set_xticks(range(1, len(cond_order) + 1))
    ax_a.set_xticklabels(cond_order, fontsize=9)
    ax_a.set_ylabel("Disconnected Components", fontsize=9.5, fontweight='bold')
    ax_a.set_title("Network Fragmentation", fontsize=10.5, fontweight="bold")
    ax_a.grid(axis="y", alpha=0.3)
    add_panel_label(ax_a, 'a', x=-0.12, y=1.08)

    # --------------------------------------------------------------------------
    # Panel B: Small-World Sigma (Col 1, Row 2)
    # --------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[1, 0])
    col_b = "graph_small_world_sigma"
    data_b = [df.loc[df["condition"] == c, col_b].dropna().values for c in cond_order]
    means_b = [np.nanmean(d) if len(d)>0 else 0 for d in data_b]
    sems_b = [np.nanstd(d)/np.sqrt(max(len(d),1)) if len(d)>0 else 0 for d in data_b]

    ax_b.bar(cond_order, means_b, yerr=sems_b, capsize=4,
             color=[colors[c] for c in cond_order], alpha=0.85, edgecolor="black", width=0.6)
    ax_b.axhline(y=1.0, color="red", linestyle="--", alpha=0.7, label="σ = 1 (Random)")
    ax_b.set_ylabel("Small-World σ", fontsize=9.5, fontweight='bold')
    ax_b.set_title("Small-World Topology (σ)", fontsize=10.5, fontweight="bold")
    ax_b.legend(fontsize=8, loc="upper right")
    ax_b.grid(axis="y", alpha=0.3)
    add_panel_label(ax_b, 'b', x=-0.12, y=1.08)

    # --------------------------------------------------------------------------
    # Panel C: Global Efficiency (Col 1, Row 3)
    # --------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[2, 0])
    col_c = "graph_efficiency"
    data_c = [df.loc[df["condition"] == c, col_c].dropna().values for c in cond_order]
    parts_c = ax_c.violinplot(data_c, showmeans=True, showmedians=False)
    for j, body in enumerate(parts_c["bodies"]):
        body.set_facecolor(colors[cond_order[j]])
        body.set_alpha(0.7)
    parts_c["cmeans"].set_color("black")
    parts_c["cbars"].set_color("#888888")
    parts_c["cmins"].set_color("#888888")
    parts_c["cmaxes"].set_color("#888888")

    ax_c.set_xticks(range(1, len(cond_order) + 1))
    ax_c.set_xticklabels(cond_order, fontsize=9)
    ax_c.set_ylabel("Global Efficiency (1/d)", fontsize=9.5, fontweight='bold')
    ax_c.set_title("Network Global Efficiency", fontsize=10.5, fontweight="bold")
    ax_c.grid(axis="y", alpha=0.3)
    add_panel_label(ax_c, 'c', x=-0.12, y=1.08)

    # --------------------------------------------------------------------------
    # Panel D: Compact Scatter Plot (Col 2, Row 1)
    # --------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[0, 1])
    x_col = "graph_n_components"
    y_col = "graph_largest_component_frac"

    for cond in cond_order:
        sub = df[df["condition"] == cond].dropna(subset=[x_col, y_col])
        ax_d.scatter(sub[x_col], sub[y_col], c=colors[cond], label=cond,
                     alpha=0.6, s=20, edgecolors="none")

    ax_d.set_xlabel("Disconnected Components (Fragmentation)", fontsize=9, fontweight='bold')
    ax_d.set_ylabel("Largest Component Frac", fontsize=9, fontweight='bold')
    ax_d.set_title("Fragmentation vs Network Integrity", fontsize=10.5, fontweight="bold")
    ax_d.legend(fontsize=8, loc="upper right", framealpha=0.9, ncol=2)
    ax_d.grid(alpha=0.3)
    add_panel_label(ax_d, 'd', x=-0.10, y=1.08)

    # --------------------------------------------------------------------------
    # Panel E: Full Cohen's d Effect Size Heatmap (Col 2, Row 2 & 3 span - ALL 24 features)
    # --------------------------------------------------------------------------
    ax_e = fig.add_subplot(gs[1:3, 1])
    graph_cols = [c for c in df.columns if c.startswith("graph_") or c.startswith("spatial_")]

    def _cohend(x, y):
        nx_len, ny_len = len(x), len(y)
        if nx_len < 2 or ny_len < 2: return np.nan
        dof = nx_len + ny_len - 2
        s = np.sqrt(((nx_len - 1) * np.var(x, ddof=1) + (ny_len - 1) * np.var(y, ddof=1)) / dof)
        return (np.mean(x) - np.mean(y)) / s if s > 0 else np.nan

    dmso = df[df["condition"] == "DMSO"]
    conditions = [c for c in cond_order if c != "DMSO"]

    # Include ALL 24 graph and spatial features sorted by max effect size
    all_d = []
    for col in graph_cols:
        max_d = max(abs(_cohend(df[df["condition"]==c][col].dropna(), dmso[col].dropna())) for c in conditions)
        all_d.append((max_d, col))
    all_d.sort(reverse=True)
    all_24_cols = [col for _, col in all_d]

    matrix = []
    for col in all_24_cols:
        row_d = []
        for cond in conditions:
            other = df[df["condition"] == cond]
            d = _cohend(other[col].dropna(), dmso[col].dropna())
            row_d.append(d)
        matrix.append(row_d)

    matrix = np.array(matrix)
    labels = [c.replace("graph_", "g:").replace("spatial_", "s:") for c in all_24_cols]

    vmax = np.nanmax(np.abs(matrix))
    vmax = max(vmax, 0.5)
    im = ax_e.imshow(matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

    ax_e.set_xticks(range(len(conditions)))
    ax_e.set_xticklabels(conditions, fontsize=9.5)
    ax_e.set_yticks(range(len(labels)))
    ax_e.set_yticklabels(labels, fontsize=7.5)
    ax_e.set_title("Cohen's d vs DMSO — All 24 Graph & Spatial Features", fontsize=10.5, fontweight="bold")

    for i in range(len(labels)):
        for j in range(len(conditions)):
            val = matrix[i, j]
            if not np.isnan(val):
                color = "white" if abs(val) > vmax * 0.55 else "black"
                ax_e.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.0, color=color)

    fig.colorbar(im, ax=ax_e, label="Cohen's d", shrink=0.9, pad=0.03)
    add_panel_label(ax_e, 'e', x=-0.10, y=1.04)

    plt.suptitle("Figure 4. Graph-Theoretic & Spatial Analysis of Mitochondrial Network Topology",
                 fontsize=13.5, fontweight='bold', y=0.99)

    fig.savefig(OUT / "fig4_graph_topology.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {OUT / 'fig4_graph_topology.png'} (600 DPI - All 24 features in E)")


# ==============================================================================
# FIGURE 5: Spatial Mito-Nucleus Panel
# ==============================================================================
def create_fig5_spatial():
    """Assemble Figure 5: Spatial Mito-Nucleus Relationships."""
    fig = plt.figure(figsize=(12, 8), dpi=600)
    ax = fig.add_subplot(111)

    src_dir = C.OUTPUT / "graph_analysis"
    img_sp = Image.open(src_dir / "spatial_features_boxplots.png")
    ax.imshow(img_sp)
    ax.axis('off')

    plt.title("Figure 5. Spatial Mito-Nucleus Relationship Disruption in Senescence",
              fontsize=13, fontweight='bold', pad=12)
    plt.tight_layout()
    fig.savefig(OUT / "fig5_spatial_mitonuc.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {OUT / 'fig5_spatial_mitonuc.png'}")


# ==============================================================================
# FIGURE 6: Multi-Modal Ablation Panel
# ==============================================================================
def create_fig6_ablation():
    """Assemble Figure 6: Multi-Modal Feature Ablation & Fusion."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=600, gridspec_kw={'width_ratios': [1.3, 1]})

    src_mod = C.OUTPUT / "multimodal"
    img_bar = Image.open(src_mod / "modality_performance_bar.png")
    img_cm = Image.open(src_mod / "fusion_confusion_matrix.png")

    axes[0].imshow(img_bar)
    axes[0].axis('off')
    add_panel_label(axes[0], 'a', x=0.02, y=0.98)

    axes[1].imshow(img_cm)
    axes[1].axis('off')
    add_panel_label(axes[1], 'b', x=0.02, y=0.98)

    plt.suptitle("Figure 6. Multi-Modal Feature Ablation & Fusion Model Performance",
                 fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout()
    fig.savefig(OUT / "fig6_multimodal_ablation.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {OUT / 'fig6_multimodal_ablation.png'}")


# ==============================================================================
# FIGURE 7: Unsupervised Phenotype Landscape Panel
# ==============================================================================
def create_fig7_contrastive():
    """Assemble Figure 7: Unsupervised Phenotype Landscape & Distance Matrix."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=600, gridspec_kw={'width_ratios': [1.2, 1]})

    src_con = C.OUTPUT / "contrastive"
    img_land = Image.open(src_con / "contrastive_landscape.png")
    img_dist = Image.open(src_con / "phenotype_distance_matrix.png")

    axes[0].imshow(img_land)
    axes[0].axis('off')
    add_panel_label(axes[0], 'a', x=0.02, y=0.98)

    axes[1].imshow(img_dist)
    axes[1].axis('off')
    add_panel_label(axes[1], 'b', x=0.02, y=0.98)

    plt.suptitle("Figure 7. Unsupervised Phenotype Landscape & Centroid Distance Matrix",
                 fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout()
    fig.savefig(OUT / "fig7_unsupervised_landscape.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {OUT / 'fig7_unsupervised_landscape.png'}")


# ==============================================================================
# FIGURE 8: SHAP Explainability Panel
# ==============================================================================
def create_fig8_shap():
    """Assemble Figure 8: SHAP Beeswarm Summary & Feature Attribution."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), dpi=600, gridspec_kw={'width_ratios': [1.2, 1]})

    src_exp = C.OUTPUT / "explain"
    img_summary = Image.open(src_exp / "shap_summary.png")
    img_bgal = Image.open(src_exp / "shap_bgal_bar.png")

    axes[0].imshow(img_summary)
    axes[0].axis('off')
    add_panel_label(axes[0], 'a', x=0.02, y=0.98)

    axes[1].imshow(img_bgal)
    axes[1].axis('off')
    add_panel_label(axes[1], 'b', x=0.02, y=0.98)

    plt.suptitle("Figure 8. SHAP Explainability & Feature Attribution Analysis",
                 fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout()
    fig.savefig(OUT / "fig8_explainability_shap.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {OUT / 'fig8_explainability_shap.png'}")


# ==============================================================================
# FIGURE 9 (MANUSCRIPT FIGURE 10): Deep Learning Benchmarks & Multimodal Panel
# ==============================================================================
def create_fig9_benchmarks():
    """Assemble Figure 10: Multi-Model AI Benchmarks, Late Fusion, GNN, and Senescence Score."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 11.5), dpi=600)

    src_fusion = C.OUTPUT / "multimodal_fusion_ensemble"
    src_gnn = C.OUTPUT / "gnn"
    src_sen = C.OUTPUT / "senescence"

    img_comp = Image.open(src_fusion / "multimodal_model_comparison.png")
    img_fus_cm = Image.open(src_fusion / "confusion_matrix_5class.png")
    img_gnn_comp = Image.open(src_gnn / "gnn_architecture_comparison.png")
    img_gnn_cm = Image.open(src_gnn / "gnn_confusion_matrix_5class.png")
    img_bar = Image.open(src_sen / "score_fraction_bar.png")
    img_roc = Image.open(src_sen / "roc_inflammation_vs_sen.png")

    # Panel A: All Models & Modalities Comparison
    axes[0, 0].imshow(img_comp)
    axes[0, 0].axis('off')
    add_panel_label(axes[0, 0], 'a', x=0.01, y=0.98)

    # Panel B: Multimodal Late Fusion 5-Class Confusion Matrix (72.8% Acc)
    axes[0, 1].imshow(img_fus_cm)
    axes[0, 1].axis('off')
    add_panel_label(axes[0, 1], 'b', x=0.01, y=0.98)

    # Panel C: Graph Neural Network Benchmark Comparison (GAT vs GraphSAGE vs GCN vs Tabular)
    axes[0, 2].imshow(img_gnn_comp)
    axes[0, 2].axis('off')
    add_panel_label(axes[0, 2], 'c', x=0.01, y=0.98)

    # Panel D: MitoGAT 5-Class Confusion Matrix (Direct Skeleton Graph Reasoning)
    axes[1, 0].imshow(img_gnn_cm)
    axes[1, 0].axis('off')
    add_panel_label(axes[1, 0], 'd', x=0.01, y=0.98)

    # Panel E: Single-Cell Senescence Burden Validation
    axes[1, 1].imshow(img_bar)
    axes[1, 1].axis('off')
    add_panel_label(axes[1, 1], 'e', x=0.01, y=0.98)

    # Panel F: Binary Inflammation vs Senescence ROC Curve
    axes[1, 2].imshow(img_roc)
    axes[1, 2].axis('off')
    add_panel_label(axes[1, 2], 'f', x=0.01, y=0.98)

    plt.suptitle("Figure 10. Multi-Model AI Benchmarks, Multimodal Late-Fusion, Graph Attention Networks, and Senescence Scoring",
                 fontsize=13.5, fontweight='bold', y=0.99)
    plt.tight_layout()
    fig.savefig(OUT / "fig9_model_benchmarks.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {OUT / 'fig9_model_benchmarks.png'} (6-panel publication composite at 600 DPI)")


def main():
    print("=" * 60)
    print("Generating Publication Figures in output/figures/")
    print("=" * 60)

    create_fig1_workflow()
    create_fig4_graph_topology()
    create_fig5_spatial()
    create_fig6_ablation()
    create_fig7_contrastive()
    create_fig8_shap()
    create_fig9_benchmarks()

    print("\n✓ All manuscript main figures successfully created in output/figures/")


if __name__ == "__main__":
    main()
