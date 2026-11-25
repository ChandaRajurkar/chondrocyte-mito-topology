"""
Statistical analysis and visualization of graph-theoretic mitochondrial features.

Produces:
  - Violin plots of all graph features across conditions
  - Small-world sigma comparison figure
  - Heatmap of graph feature effect sizes (Cohen's d)
  - Network topology summary table
  - Example graph visualizations per condition

Run:
    python -m pipeline.graph_analysis

Requires: output/features/single_cell_features.csv
          (must contain graph_* and spatial_* columns — re-run run_pipeline first)
"""
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats
from pathlib import Path

try:
    from . import config as C
except (ImportError, ValueError):
    from pipeline import config as C

warnings.filterwarnings("ignore")

OUT = C.OUTPUT / "graph_analysis"


def _cohend(a, b):
    """Cohen's d effect size."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    sp = np.sqrt(((na - 1) * a.std(ddof=1) ** 2 + (nb - 1) * b.std(ddof=1) ** 2) / (na + nb - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else np.nan


def load_data():
    csv = C.resolve_data(C.FEATURE_DIR / "single_cell_features.csv", "single_cell_features.csv")
    if not csv.exists():
        raise FileNotFoundError(f"Run pipeline first: {csv}")
    df = pd.read_csv(csv)
    graph_cols = [c for c in df.columns if c.startswith("graph_") or c.startswith("spatial_")]
    if not graph_cols:
        raise ValueError("No graph/spatial features found. Re-run pipeline with updated code.")
    return df, graph_cols


def violin_plots(df, graph_cols):
    """Violin plots of all graph/spatial features across conditions."""
    n = len(graph_cols)
    ncols = 4
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = axes.flatten()

    cond_order = C.CONDITIONS
    colors = {"DMSO": "#4CAF50", "IL13": "#2196F3", "TNFa": "#FF5722",
              "H2o2": "#FF9800", "bgal": "#9C27B0"}

    for i, col in enumerate(graph_cols):
        ax = axes[i]
        data = [df.loc[df["condition"] == c, col].dropna().values for c in cond_order]
        parts = ax.violinplot(data, showmeans=True, showmedians=True)

        for j, body in enumerate(parts["bodies"]):
            body.set_facecolor(colors[cond_order[j]])
            body.set_alpha(0.7)

        ax.set_xticks(range(1, len(cond_order) + 1))
        ax.set_xticklabels(cond_order, fontsize=9)
        ax.set_title(col.replace("graph_", "").replace("spatial_", ""), fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

        # Kruskal-Wallis p-value
        valid = [d for d in data if len(d) > 0]
        if len(valid) >= 2:
            try:
                _, p = stats.kruskal(*valid)
                ax.text(0.98, 0.98, f"p={p:.1e}", transform=ax.transAxes,
                        ha="right", va="top", fontsize=8,
                        color="red" if p < 0.001 else "orange" if p < 0.05 else "gray")
            except Exception:
                pass

    for i in range(n, len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.suptitle("Graph-Theoretic & Spatial Mitochondrial Features", fontsize=14, fontweight="bold", y=0.99)
    fig.savefig(OUT / "violin_graph_spatial_all.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {OUT / 'violin_graph_spatial_all.png'}")


def effect_size_heatmap(df, graph_cols):
    """Heatmap of Cohen's d vs DMSO for all graph/spatial features."""
    dmso = df[df["condition"] == "DMSO"]
    conditions = [c for c in C.CONDITIONS if c != "DMSO"]

    matrix = []
    for col in graph_cols:
        row_d = []
        for cond in conditions:
            other = df[df["condition"] == cond]
            d = _cohend(other[col].dropna(), dmso[col].dropna())
            row_d.append(d)
        matrix.append(row_d)

    matrix = np.array(matrix)
    labels = [c.replace("graph_", "g:").replace("spatial_", "s:") for c in graph_cols]

    fig, ax = plt.subplots(figsize=(8, max(6, len(graph_cols) * 0.4)))
    vmax = np.nanmax(np.abs(matrix))
    vmax = max(vmax, 0.5)
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels(conditions, fontsize=10)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_title("Cohen's d vs DMSO — Graph & Spatial Features", fontsize=12, fontweight="bold")

    # Annotate cells
    for i in range(len(labels)):
        for j in range(len(conditions)):
            val = matrix[i, j]
            if not np.isnan(val):
                color = "white" if abs(val) > vmax * 0.6 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=8, color=color)

    plt.colorbar(im, ax=ax, label="Cohen's d", shrink=0.8)
    plt.tight_layout()
    fig.savefig(OUT / "effect_sizes_graph_spatial.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {OUT / 'effect_sizes_graph_spatial.png'}")


def small_world_figure(df):
    """Focused figure on small-world sigma across conditions."""
    col = "graph_small_world_sigma"
    if col not in df.columns:
        print("[skip] graph_small_world_sigma not in data")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel A: Violin plot of small-world sigma
    ax = axes[0]
    cond_order = C.CONDITIONS
    colors = {"DMSO": "#4CAF50", "IL13": "#2196F3", "TNFa": "#FF5722",
              "H2o2": "#FF9800", "bgal": "#9C27B0"}

    data = [df.loc[df["condition"] == c, col].dropna().values for c in cond_order]
    parts = ax.violinplot(data, showmeans=True, showmedians=True)
    for j, body in enumerate(parts["bodies"]):
        body.set_facecolor(colors[cond_order[j]])
        body.set_alpha(0.7)

    ax.axhline(y=1.0, color="red", linestyle="--", alpha=0.5, label="σ = 1 (random)")
    ax.set_xticks(range(1, len(cond_order) + 1))
    ax.set_xticklabels(cond_order, fontsize=11)
    ax.set_ylabel("Small-world σ", fontsize=12)
    ax.set_title("A. Small-World Topology by Condition", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Bar chart of means with error bars
    ax = axes[1]
    means = [np.nanmean(d) for d in data]
    sems = [np.nanstd(d) / np.sqrt(max(len(d), 1)) for d in data]

    bars = ax.bar(cond_order, means, yerr=sems, capsize=5,
                  color=[colors[c] for c in cond_order], alpha=0.8, edgecolor="black")
    ax.axhline(y=1.0, color="red", linestyle="--", alpha=0.5, label="σ = 1 (random)")
    ax.set_ylabel("Mean Small-world σ", fontsize=12)
    ax.set_title("B. Mean Small-World Sigma ± SEM", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT / "small_world_comparison.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {OUT / 'small_world_comparison.png'}")


def topology_summary_table(df, graph_cols):
    """Per-condition means table for all graph/spatial features."""
    summary = df.groupby("condition")[graph_cols].agg(["mean", "std", "count"])
    summary.to_csv(OUT / "graph_spatial_summary.csv")
    print(f"[saved] {OUT / 'graph_spatial_summary.csv'}")

    # Clean means-only table
    means = df.groupby("condition")[graph_cols].mean()
    means = means.reindex(C.CONDITIONS)
    means.to_csv(OUT / "graph_spatial_means.csv", float_format="%.4f")
    print(f"[saved] {OUT / 'graph_spatial_means.csv'}")
    print("\n=== Graph/Spatial Feature Means ===")
    print(means.T.to_string(float_format=lambda x: f"{x:.3f}"))


def fragmentation_vs_connectivity_scatter(df):
    """Scatter: n_components vs clustering_coeff, colored by condition."""
    x_col = "graph_n_components"
    y_col = "graph_clustering_coeff"
    if x_col not in df.columns or y_col not in df.columns:
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {"DMSO": "#4CAF50", "IL13": "#2196F3", "TNFa": "#FF5722",
              "H2o2": "#FF9800", "bgal": "#9C27B0"}

    for cond in C.CONDITIONS:
        sub = df[df["condition"] == cond].dropna(subset=[x_col, y_col])
        ax.scatter(sub[x_col], sub[y_col], c=colors[cond], label=cond,
                   alpha=0.5, s=20, edgecolors="none")

    ax.set_xlabel("Disconnected Components (fragmentation)", fontsize=12)
    ax.set_ylabel("Clustering Coefficient (local connectivity)", fontsize=12)
    ax.set_title("Network Fragmentation vs Local Connectivity", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(OUT / "fragmentation_vs_connectivity.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {OUT / 'fragmentation_vs_connectivity.png'}")


def spatial_summary_figure(df):
    """Composite figure of spatial mito-nucleus features."""
    spatial_cols = [c for c in df.columns if c.startswith("spatial_")]
    if not spatial_cols:
        return

    n = len(spatial_cols)
    ncols = min(n, 4)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    if n == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    cond_order = C.CONDITIONS
    colors = {"DMSO": "#4CAF50", "IL13": "#2196F3", "TNFa": "#FF5722",
              "H2o2": "#FF9800", "bgal": "#9C27B0"}

    for i, col in enumerate(spatial_cols):
        ax = axes[i]
        data = [df.loc[df["condition"] == c, col].dropna().values for c in cond_order]

        bp = ax.boxplot(data, patch_artist=True, showfliers=False)
        for j, patch in enumerate(bp["boxes"]):
            patch.set_facecolor(colors[cond_order[j]])
            patch.set_alpha(0.7)

        ax.set_xticks(range(1, len(cond_order) + 1))
        ax.set_xticklabels(cond_order, fontsize=9)
        ax.set_title(col.replace("spatial_", ""), fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

    for i in range(n, len(axes)):
        axes[i].set_visible(False)

    fig.suptitle("Spatial Mito-Nucleus Relationship Features", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUT / "spatial_features_boxplots.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {OUT / 'spatial_features_boxplots.png'}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, graph_cols = load_data()

    graph_only = [c for c in graph_cols if c.startswith("graph_")]
    spatial_only = [c for c in graph_cols if c.startswith("spatial_")]

    print(f"Graph features: {len(graph_only)}, Spatial features: {len(spatial_only)}")
    print(f"Total cells: {len(df)}")

    # Generate all analyses
    topology_summary_table(df, graph_cols)
    violin_plots(df, graph_cols)
    effect_size_heatmap(df, graph_cols)
    small_world_figure(df)
    fragmentation_vs_connectivity_scatter(df)
    spatial_summary_figure(df)

    print(f"\n✓ All graph analysis outputs saved to {OUT}/")


if __name__ == "__main__":
    main()
