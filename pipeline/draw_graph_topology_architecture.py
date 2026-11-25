#!/usr/bin/env python3
"""
Generate presentation-quality 600 DPI architecture schematic for the
Graph Topology Pipeline and Model.

Covers:
  Stage 1: Multi-Channel Airyscan Imaging & Per-Cell Mitochondrial Masking
  Stage 2: Morphological Thinning & Skeleton Extraction (skan)
  Stage 3: Mathematical Graph Construction G = (V, E, W) via NetworkX
  Stage 4: 16-Dimensional Graph Topology Metric Extraction
  Stage 5: Graph Modeling (PyG Graph Neural Network + Interpretable RF / SHAP)
  Stage 6: Biological Phenotype Classification (Senescence Catastrophe vs Inflammatory Elaboration)

Run:
    python3 -m pipeline.draw_graph_topology_architecture
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
import numpy as np

DPI = 600
ROOT = Path(__file__).resolve().parent.parent
OUT_PATHS = [
    ROOT / "output" / "figures" / "arch_graph_topology.png",
]

# Color Palette (Publication Grade)
INK = "#1A2530"
C_BG = "#F8FAFC"
C_STAGE = "#FFFFFF"
C_ACCENT_BLUE = "#1E40AF"     # Royal Blue
C_ACCENT_CYAN = "#0284C7"     # Cyan
C_ACCENT_GREEN = "#15803D"    # Emerald
C_ACCENT_AMBER = "#D97706"    # Amber
C_ACCENT_PURPLE = "#6D28D9"   # Purple
C_ACCENT_RED = "#DC2626"      # Coral Red

C_BLOCK_BORDER = "#CBD5E1"
C_ARROW = "#475569"

def draw_card(ax, x, y, w, h, title, subtitle="", fc=C_STAGE, ec=C_BLOCK_BORDER, lw=1.5, title_color=INK, header_bg=None):
    """Draw an elegant modern card container."""
    # Shadow
    ax.add_patch(FancyBboxPatch((x + 0.08, y - 0.08), w, h, boxstyle="round,pad=0.08",
                                fc="#0000000d", ec="none", zorder=2))
    # Main box
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                                fc=fc, ec=ec, lw=lw, zorder=3))
    
    # Optional header bar
    if header_bg:
        hh = 0.55
        ax.add_patch(FancyBboxPatch((x, y + h - hh), w, hh, boxstyle="round,pad=0.08",
                                    fc=header_bg, ec="none", zorder=4))
        ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center",
                fontsize=9.5, weight="bold", color="white", zorder=5)
    else:
        ax.text(x + w / 2, y + h - 0.35, title, ha="center", va="center",
                fontsize=9.5, weight="bold", color=title_color, zorder=5)
        
    if subtitle and not header_bg:
        ax.text(x + w / 2, y + h - 0.7, subtitle, ha="center", va="center",
                fontsize=7.5, color="#64748B", style="italic", zorder=5)

def draw_pill(ax, x, y, w, h, text, fc, tc="white", fs=7.5, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04",
                                fc=fc, ec="none", zorder=6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, weight="bold" if bold else "normal", zorder=7)

def connect(ax, x0, y0, x1, y1, label="", rad=0.0, color=C_ARROW, lw=1.8):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                mutation_scale=14, color=color, lw=lw,
                                connectionstyle=f"arc3,rad={rad}", zorder=8))
    if label:
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        ax.text(mx, my + 0.15, label, ha="center", va="bottom", fontsize=7.5,
                weight="bold", color=color, zorder=9,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))

def build_schematic():
    fig, ax = plt.subplots(figsize=(20, 10), dpi=DPI)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 10)
    ax.axis("off")
    fig.patch.set_facecolor(C_BG)

    # Main Title & Subtitle Banner
    ax.text(10.0, 9.55, "MITOCHONDRIAL NETWORK GRAPH TOPOLOGY ARCHITECTURE",
            ha="center", va="center", fontsize=16, weight="bold", color=INK)
    ax.text(10.0, 9.15, "End-to-End Mathematical Graph Construction, Topological Feature Extraction, and AI Classification Pipeline",
            ha="center", va="center", fontsize=10, color="#475569")

    # =========================================================================
    # COLUMN 1: IMAGE & SKELETON (x = 0.8 to 4.2)
    # =========================================================================
    draw_card(ax, 0.8, 1.2, 3.4, 7.4, "1. IMAGE & SKELETON", header_bg=C_ACCENT_BLUE)
    
    # Box 1A: Input Image
    draw_card(ax, 1.0, 6.0, 3.0, 2.0, "Confocal Acquisition", subtitle="Zeiss LSM 980 Airyscan", fc="#F1F5F9", ec="#CBD5E1")
    draw_pill(ax, 1.2, 6.7, 2.6, 0.35, "PK Mito Red (Channel 1)", fc="#BE123C")
    draw_pill(ax, 1.2, 6.2, 2.6, 0.35, "Hoechst & DIC (Ch 2 & 3)", fc="#0369A1")
    ax.text(2.5, 5.75, "Source: io_utils.py / segmentation.py", ha="center", fontsize=6.5, color="#64748B")

    # Box 1B: Per-Cell Binary Masking
    draw_card(ax, 1.0, 3.7, 3.0, 1.8, "Organelle Segmentation", fc="#F8FAFC", ec="#CBD5E1")
    ax.text(2.5, 4.8, "• White Top-Hat Filter (disk r=3)\n• Li Thresholding (Mito signal)\n• Watershed over DIC (Cell body)\nMito Mask = M_mito ∩ M_cell",
            ha="center", va="center", fontsize=7.2, color=INK)
    ax.text(2.5, 3.45, "Code: segmentation.py", ha="center", fontsize=6.5, color="#64748B")

    # Box 1C: Morphological Skeletonization
    draw_card(ax, 1.0, 1.5, 3.0, 1.7, "Skeleton Extraction", fc="#EFF6FF", ec="#93C5FD")
    ax.text(2.5, 2.4, "Lee's Medial Axis Thinning:\nS = morphology.skeletonize(M)\nReduces branches to 1-pixel width\nPreserves network topology",
            ha="center", va="center", fontsize=7.2, color=INK)
    ax.text(2.5, 1.35, "Code: graph_features.py (skan)", ha="center", fontsize=6.5, color="#2563EB", weight="bold")

    connect(ax, 2.5, 6.0, 2.5, 5.5, label="Thresholding")
    connect(ax, 2.5, 3.7, 2.5, 3.2, label="Thinning")

    # =========================================================================
    # COLUMN 2: GRAPH FORMULATION (x = 4.7 to 8.2)
    # =========================================================================
    draw_card(ax, 4.8, 1.2, 3.5, 7.4, "2. GRAPH FORMULATION", header_bg=C_ACCENT_CYAN)

    draw_card(ax, 5.0, 6.2, 3.1, 1.8, "Skeleton Analysis (skan)", fc="#F0F9FF", ec="#BAE6FD")
    ax.text(6.55, 7.2, "Analyze Pixel Connectivity (3×3):\n• Degree = 1: Endpoint (leaf)\n• Degree = 2: Path pixel (edge)\n• Degree ≥ 3: Branch junction",
            ha="center", va="center", fontsize=7.2, color=INK)

    draw_card(ax, 5.0, 3.3, 3.1, 2.4, "NetworkX Undirected Graph G", fc="#FFFFFF", ec=C_ACCENT_CYAN, lw=2.0)
    ax.text(6.55, 5.05, "G = (V, E, W)", ha="center", fontsize=10, weight="bold", color=C_ACCENT_CYAN)
    ax.text(6.55, 4.3, "Nodes (V):\n  Junctions (deg ≥ 3) & Endpoints (deg = 1)\nEdges (E):\n  Traced skeleton pixel branches\nWeights (W):\n  Euclidean branch length (μm)",
            ha="center", va="center", fontsize=7.3, color=INK)
    ax.text(6.55, 3.15, "Code: mito_graph_object() in graph_features.py", ha="center", fontsize=6.5, color="#0284C7", weight="bold")

    # Mini Visual Graph Diagram in Box
    gx, gy = 5.5, 1.9
    ax.add_patch(Circle((gx, gy), 0.12, fc="#BE123C", ec="black", lw=0.8, zorder=6))
    ax.add_patch(Circle((gx + 1.0, gy + 0.4), 0.12, fc="#0284C7", ec="black", lw=0.8, zorder=6))
    ax.add_patch(Circle((gx + 2.0, gy), 0.12, fc="#BE123C", ec="black", lw=0.8, zorder=6))
    ax.add_patch(Circle((gx + 1.0, gy - 0.5), 0.12, fc="#0284C7", ec="black", lw=0.8, zorder=6))
    ax.plot([gx, gx + 1.0, gx + 2.0], [gy, gy + 0.4, gy], color="#334155", lw=2, zorder=5)
    ax.plot([gx + 1.0, gx + 1.0], [gy + 0.4, gy - 0.5], color="#334155", lw=2, zorder=5)
    ax.text(6.55, 1.45, "Blue = Branch Junction  |  Red = Endpoint", ha="center", fontsize=6.8, color="#475569")

    connect(ax, 4.0, 2.35, 5.0, 2.35, rad=0.0)
    connect(ax, 6.55, 6.2, 6.55, 5.7, label="Node/Edge Mapping")

    # =========================================================================
    # COLUMN 3: FEATURE EXTRACTION (x = 8.8 to 12.3)
    # =========================================================================
    draw_card(ax, 8.8, 1.2, 3.6, 7.4, "3. 16 TOPOLOGY METRICS", header_bg=C_ACCENT_AMBER)

    draw_card(ax, 9.0, 6.4, 3.2, 1.6, "Network Fragmentation", fc="#FFFBEB", ec="#FDE68A")
    ax.text(10.6, 7.25, "• graph_n_components (Count)\n• graph_largest_component_frac (LCC)\n• graph_n_nodes, graph_n_edges",
            ha="center", va="center", fontsize=7.2, color=INK)

    draw_card(ax, 9.0, 4.6, 3.2, 1.6, "Connectivity & Degree", fc="#FFFBEB", ec="#FDE68A")
    ax.text(10.6, 5.45, "• graph_mean_degree / max_degree\n• graph_density (2m / n(n-1))\n• graph_assortativity (deg correlation)",
            ha="center", va="center", fontsize=7.2, color=INK)

    draw_card(ax, 9.0, 2.8, 3.2, 1.6, "Efficiency & Small-World", fc="#FFFBEB", ec="#FDE68A")
    ax.text(10.6, 3.65, "• graph_efficiency (Harmonic mean dist)\n• graph_small_world_sigma (σ = C_norm/L_norm)\n• graph_clustering_coeff, avg_path",
            ha="center", va="center", fontsize=7.2, color=INK)

    draw_card(ax, 9.0, 1.4, 3.2, 1.2, "Modularity & Hub Centrality", fc="#FFFBEB", ec="#FDE68A")
    ax.text(10.6, 2.05, "• graph_modularity (Greedy Newman Q)\n• graph_betweenness_max (Bottlenecks)\n• graph_transitivity (Triangles)",
            ha="center", va="center", fontsize=7.2, color=INK)

    connect(ax, 8.1, 4.5, 9.0, 4.5, label="nx metrics")

    # =========================================================================
    # COLUMN 4: GRAPH MODELING (x = 12.9 to 16.4)
    # =========================================================================
    draw_card(ax, 12.9, 1.2, 3.5, 7.4, "4. GRAPH AI & MODELING", header_bg=C_ACCENT_PURPLE)

    # Path A: PyTorch Geometric GNN
    draw_card(ax, 13.1, 4.7, 3.1, 3.3, "PyTorch Geometric GNN", fc="#FAF5FF", ec="#E9D5FF")
    draw_pill(ax, 13.3, 7.1, 2.7, 0.35, "★ MitoGAT (8-Head Attn) · 0.479", fc="#7C3AED")
    draw_pill(ax, 13.3, 6.6, 2.7, 0.35, "MitoGraphSAGE · 0.458", fc="#9333EA")
    draw_pill(ax, 13.3, 6.1, 2.7, 0.35, "MitoGCN (Graph Conv) · 0.450", fc="#A855F7")
    ax.text(14.65, 5.5, "Node: Deg, Int, Leaf | Edge: Length (μm)\nGlobal Mean Pooling → MLP Head\n3-Class Acc: 0.584  ·  Macro-F1: 0.462",
            ha="center", va="center", fontsize=6.8, color=INK)
    ax.text(14.65, 4.85, "Code: pipeline/gnn_classifier.py", ha="center", fontsize=6.5, color="#6D28D9", weight="bold")

    # Path B: Tabular RF & SHAP
    draw_card(ax, 13.1, 1.4, 3.1, 3.0, "Interpretable Tree Classifier", fc="#F8FAFC", ec="#CBD5E1")
    draw_pill(ax, 13.3, 3.6, 2.7, 0.35, "Random Forest (Baseline: 0.424)", fc="#16A34A")
    ax.text(14.65, 2.85, "• 16 Graph + 8 Spatial features\n• 5-Fold Field-Grouped CV\n• TreeSHAP Attribution\nTop Discriminators: LCC & Eff\n★ GAT yields +5.5% over tabular",
            ha="center", va="center", fontsize=7.1, color=INK)
    ax.text(14.65, 1.35, "Code: multimodal_late_fusion.py", ha="center", fontsize=6.5, color="#15803D", weight="bold")

    connect(ax, 12.2, 5.4, 13.1, 6.5, label="nx_to_pyg()")
    connect(ax, 12.2, 4.0, 13.1, 2.9, label="features.csv")

    # =========================================================================
    # COLUMN 5: BIOLOGICAL DISCOVERY (x = 16.9 to 19.4)
    # =========================================================================
    draw_card(ax, 16.9, 1.2, 2.7, 7.4, "5. DISCOVERIES", header_bg=C_ACCENT_RED)

    # Phenotype 1
    draw_card(ax, 17.1, 5.2, 2.3, 2.8, "Senescence:\nTopological\nCatastrophe", fc="#FEF2F2", ec="#FECACA")
    ax.text(18.25, 6.3, "• 2.4× Fragmentation\n  (58.3 components)\n• LCC Collapse:\n  33.2% (d = -1.67)\n• 41% Small-World Loss\n• 52% Efficiency Drop",
            ha="center", va="center", fontsize=7.2, color="#991B1B", weight="bold")

    # Phenotype 2
    draw_card(ax, 17.1, 1.5, 2.3, 3.2, "TNF-α Inflammation:\nHyper-Connected\nElaboration", fc="#F0FDF4", ec="#BBF7D0")
    ax.text(18.25, 2.8, "• Fewest components:\n  17.2 per cell\n• Highest LCC:\n  77.2% connected\n• Highest Efficiency:\n  0.161 (1/d)\n• Highest Betweenness:\n  Hub-spoke network",
            ha="center", va="center", fontsize=7.2, color="#166534", weight="bold")

    connect(ax, 16.2, 6.5, 17.1, 6.5, label="Prediction")
    connect(ax, 16.2, 2.9, 17.1, 2.9, label="Prediction")

    # Save to both locations
    for p in OUT_PATHS:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor=C_BG)
        print(f"✓ Saved: {p} ({DPI} DPI)")
    plt.close(fig)

if __name__ == "__main__":
    build_schematic()
