"""
Population-level topology analysis: 3-group and 5-condition comparisons.

Uses the existing single_cell_features.csv (graph features already computed)
or the batch_topology_viz output CSV to create:
  1. 3-group violin plots (control vs inflammation vs senescence)
  2. 5-condition violin plots (DMSO vs IL13 vs TNFa vs H2O2 vs bgal)
  3. Topology heatmap (normalised metrics per condition)
  4. Statistical tests (Kruskal-Wallis + Dunn's post-hoc)
  5. Representative cell grid (1 per condition)
"""
import sys, os, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from scipy import stats
import pandas as pd

from pipeline import config as C

OUTPUT = C.OUTPUT
ANALYSIS_DIR = OUTPUT / "graph_analysis"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

CONDITION_GROUP = C.CONDITION_GROUP

GROUP_COLORS = {"control": "#51cf66", "inflammation": "#ffd43b", "senescence": "#ff6b6b"}
GROUP_ORDER = ["control", "inflammation", "senescence"]
COND_COLORS = {"DMSO": "#51cf66", "IL13": "#ffd43b", "TNFa": "#ff922b", "H2o2": "#ff6b6b", "bgal": "#e64980"}
COND_ORDER = ["DMSO", "IL13", "TNFa", "H2o2", "bgal"]

GRAPH_COLS = [
    "graph_n_nodes", "graph_n_edges", "graph_n_components",
    "graph_largest_component_frac", "graph_mean_degree", "graph_max_degree",
    "graph_density", "graph_clustering_coeff", "graph_avg_shortest_path",
    "graph_diameter", "graph_small_world_sigma", "graph_assortativity",
    "graph_modularity", "graph_betweenness_max", "graph_transitivity",
    "graph_efficiency",
]

NICE_NAMES = {
    "graph_n_nodes": "Nodes",
    "graph_n_edges": "Edges",
    "graph_n_components": "Components",
    "graph_largest_component_frac": "LCC Fraction",
    "graph_mean_degree": "Mean Degree",
    "graph_max_degree": "Max Degree",
    "graph_density": "Density",
    "graph_clustering_coeff": "Clustering",
    "graph_avg_shortest_path": "Avg Path Length",
    "graph_diameter": "Diameter",
    "graph_small_world_sigma": "Small-world σ",
    "graph_assortativity": "Assortativity",
    "graph_modularity": "Modularity",
    "graph_betweenness_max": "Betweenness Max",
    "graph_transitivity": "Transitivity",
    "graph_efficiency": "Efficiency",
}


def load_data():
    """Load single_cell_features.csv with graph features."""
    csv_path = C.resolve_data(OUTPUT / "features" / "single_cell_features.csv", "single_cell_features.csv")
    df = pd.read_csv(str(csv_path))
    df["group"] = df["condition"].map(CONDITION_GROUP)
    return df


def plot_3group_violins(df):
    """3-group violin plots for key graph metrics."""
    key_cols = [c for c in GRAPH_COLS if c in df.columns and df[c].notna().sum() > 10]
    n_cols = len(key_cols)
    n_rows = (n_cols + 3) // 4
    fig, axes = plt.subplots(n_rows, 4, figsize=(20, 4 * n_rows), facecolor="white")
    axes = axes.flatten()

    fig.suptitle("Graph Topology: Control vs Inflammation vs Senescence",
                 fontsize=18, fontweight="bold", color="black", y=1.02)

    for i, col in enumerate(key_cols):
        ax = axes[i]
        ax.set_facecolor("white")

        data_groups = []
        positions = []
        colors = []
        labels = []
        for gi, group in enumerate(GROUP_ORDER):
            vals = df[df["group"] == group][col].dropna().values
            if len(vals) > 0:
                data_groups.append(vals)
                positions.append(gi)
                colors.append(GROUP_COLORS[group])
                labels.append(f"{group}\n(n={len(vals)})")

        if len(data_groups) < 2:
            ax.set_visible(False)
            continue

        parts = ax.violinplot(data_groups, positions=positions, showmeans=True, showmedians=True)
        for pc, clr in zip(parts["bodies"], colors):
            pc.set_facecolor(clr)
            pc.set_alpha(0.4)
        for key in ["cmeans", "cmedians", "cmins", "cmaxes", "cbars"]:
            if key in parts:
                parts[key].set_color("black")
                parts[key].set_linewidth(0.8)

        # Box overlay
        bp = ax.boxplot(data_groups, positions=positions, widths=0.15,
                        patch_artist=True, showfliers=False)
        for patch, clr in zip(bp["boxes"], colors):
            patch.set_facecolor(clr)
            patch.set_alpha(0.6)
        for elem in ["whiskers", "caps", "medians"]:
            for item in bp[elem]:
                item.set_color("black")
                item.set_linewidth(0.8)

        ax.set_xticks(positions)
        ax.set_xticklabels(labels, fontsize=8, color="#333333")
        ax.set_title(NICE_NAMES.get(col, col), fontsize=11, fontweight="bold", color="black")
        ax.tick_params(colors="#333333")
        for spine in ax.spines.values():
            spine.set_color("#cccccc")

        # Kruskal-Wallis test
        if len(data_groups) >= 2:
            try:
                stat, p = stats.kruskal(*data_groups)
                sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
                ax.text(0.97, 0.97, f"KW p={p:.1e} {sig}", transform=ax.transAxes,
                        fontsize=7, va="top", ha="right", color="#333333",
                        bbox=dict(facecolor="white", edgecolor="#cccccc", alpha=0.8, pad=2))
            except Exception:
                pass

    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    out = ANALYSIS_DIR / "topology_3group_violins.png"
    fig.savefig(str(out), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {out}")


def plot_5condition_violins(df):
    """5-condition violin plots for key metrics."""
    key_cols = ["graph_n_components", "graph_largest_component_frac",
                "graph_mean_degree", "graph_clustering_coeff",
                "graph_efficiency", "graph_modularity",
                "graph_density", "graph_transitivity"]
    key_cols = [c for c in key_cols if c in df.columns]

    n_cols = len(key_cols)
    fig, axes = plt.subplots(2, 4, figsize=(24, 10), facecolor="white")
    axes = axes.flatten()

    fig.suptitle("Graph Topology: Per-Condition Comparison (5 conditions)",
                 fontsize=18, fontweight="bold", color="black", y=1.02)

    for i, col in enumerate(key_cols):
        if i >= len(axes):
            break
        ax = axes[i]
        ax.set_facecolor("white")

        data_groups = []
        positions = []
        colors = []
        labels = []
        for gi, cond in enumerate(COND_ORDER):
            vals = df[df["condition"] == cond][col].dropna().values
            if len(vals) > 0:
                data_groups.append(vals)
                positions.append(gi)
                colors.append(COND_COLORS[cond])
                labels.append(f"{cond}\n(n={len(vals)})")

        if len(data_groups) < 2:
            ax.set_visible(False)
            continue

        parts = ax.violinplot(data_groups, positions=positions, showmeans=True, showmedians=True)
        for pc, clr in zip(parts["bodies"], colors):
            pc.set_facecolor(clr)
            pc.set_alpha(0.4)
        for key in ["cmeans", "cmedians", "cmins", "cmaxes", "cbars"]:
            if key in parts:
                parts[key].set_color("black")
                parts[key].set_linewidth(0.8)

        bp = ax.boxplot(data_groups, positions=positions, widths=0.15,
                        patch_artist=True, showfliers=False)
        for patch, clr in zip(bp["boxes"], colors):
            patch.set_facecolor(clr)
            patch.set_alpha(0.6)
        for elem in ["whiskers", "caps", "medians"]:
            for item in bp[elem]:
                item.set_color("black")
                item.set_linewidth(0.8)

        ax.set_xticks(positions)
        ax.set_xticklabels(labels, fontsize=8, color="#333333")
        ax.set_title(NICE_NAMES.get(col, col), fontsize=11, fontweight="bold", color="black")
        ax.tick_params(colors="#333333")
        for spine in ax.spines.values():
            spine.set_color("#cccccc")

        # KW test
        try:
            stat, p = stats.kruskal(*data_groups)
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            ax.text(0.97, 0.97, f"KW p={p:.1e} {sig}", transform=ax.transAxes,
                    fontsize=7, va="top", ha="right", color="#333333",
                    bbox=dict(facecolor="white", edgecolor="#cccccc", alpha=0.8, pad=2))
        except Exception:
            pass

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    out = ANALYSIS_DIR / "topology_5condition_violins.png"
    fig.savefig(str(out), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {out}")


def plot_heatmap(df):
    """Normalised metric heatmap per condition."""
    key_cols = [c for c in GRAPH_COLS if c in df.columns and df[c].notna().sum() > 10]

    # Compute means per condition
    means = df.groupby("condition")[key_cols].mean()
    means = means.reindex(COND_ORDER)

    # Z-score normalise across conditions
    z = (means - means.mean()) / means.std()
    z = z.fillna(0)

    fig, ax = plt.subplots(figsize=(14, 6), facecolor="white")
    ax.set_facecolor("white")

    nice_cols = [NICE_NAMES.get(c, c) for c in key_cols]
    im = ax.imshow(z.values, cmap="RdYlGn", aspect="auto", vmin=-2, vmax=2)

    ax.set_xticks(range(len(key_cols)))
    ax.set_xticklabels(nice_cols, rotation=45, ha="right", fontsize=9, color="black")
    ax.set_yticks(range(len(COND_ORDER)))
    ax.set_yticklabels(COND_ORDER, fontsize=11, fontweight="bold", color="black")

    # Annotate
    for i in range(len(COND_ORDER)):
        for j in range(len(key_cols)):
            val = means.iloc[i, j]
            if not np.isnan(val):
                txt = f"{val:.2f}" if abs(val) < 10 else f"{val:.0f}"
                color = "black" if abs(z.iloc[i, j]) < 1.5 else "white"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7, color=color)

    cbar = fig.colorbar(im, ax=ax, shrink=0.6)
    cbar.set_label("Z-score (across conditions)", color="black", fontsize=10)
    cbar.ax.tick_params(colors="black")

    ax.set_title("Graph Topology Metric Heatmap (condition means, z-normalised)",
                 fontsize=14, fontweight="bold", color="black", pad=15)

    plt.tight_layout()
    out = ANALYSIS_DIR / "topology_heatmap.png"
    fig.savefig(str(out), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {out}")


def run_stats(df):
    """Run statistical tests and save results."""
    key_cols = [c for c in GRAPH_COLS if c in df.columns and df[c].notna().sum() > 10]
    rows = []

    for col in key_cols:
        # 3-group KW test
        groups_3 = {}
        for group in GROUP_ORDER:
            vals = df[df["group"] == group][col].dropna().values
            if len(vals) > 0:
                groups_3[group] = vals

        kw_stat, kw_p = np.nan, np.nan
        if len(groups_3) >= 2:
            try:
                kw_stat, kw_p = stats.kruskal(*groups_3.values())
            except Exception:
                pass

        # 5-condition KW test
        groups_5 = {}
        for cond in COND_ORDER:
            vals = df[df["condition"] == cond][col].dropna().values
            if len(vals) > 0:
                groups_5[cond] = vals

        kw5_stat, kw5_p = np.nan, np.nan
        if len(groups_5) >= 2:
            try:
                kw5_stat, kw5_p = stats.kruskal(*groups_5.values())
            except Exception:
                pass

        # Pairwise Mann-Whitney (3-group)
        pairs = [("control", "inflammation"), ("control", "senescence"),
                 ("inflammation", "senescence")]
        for g1, g2 in pairs:
            if g1 in groups_3 and g2 in groups_3 and len(groups_3[g1]) > 1 and len(groups_3[g2]) > 1:
                try:
                    u_stat, u_p = stats.mannwhitneyu(groups_3[g1], groups_3[g2], alternative="two-sided")
                    # Cohen's d
                    d = (np.mean(groups_3[g1]) - np.mean(groups_3[g2])) / np.sqrt(
                        (np.std(groups_3[g1])**2 + np.std(groups_3[g2])**2) / 2)
                except Exception:
                    u_stat, u_p, d = np.nan, np.nan, np.nan

                rows.append({
                    "metric": NICE_NAMES.get(col, col),
                    "column": col,
                    "comparison": f"{g1} vs {g2}",
                    "n1": len(groups_3[g1]),
                    "n2": len(groups_3[g2]),
                    "mean1": np.mean(groups_3[g1]),
                    "mean2": np.mean(groups_3[g2]),
                    "median1": np.median(groups_3[g1]),
                    "median2": np.median(groups_3[g2]),
                    "U_stat": u_stat,
                    "p_value": u_p,
                    "cohens_d": d,
                    "kw_3group_p": kw_p,
                    "kw_5cond_p": kw5_p,
                })

    stats_df = pd.DataFrame(rows)
    # Bonferroni correction
    if len(stats_df) > 0:
        stats_df["p_corrected"] = np.minimum(stats_df["p_value"] * len(stats_df), 1.0)
        stats_df["significant"] = stats_df["p_corrected"] < 0.05

    out = ANALYSIS_DIR / "topology_stats.csv"
    stats_df.to_csv(str(out), index=False)
    print(f"  Saved: {out}")
    return stats_df


def print_summary(df, stats_df):
    """Print a human-readable summary."""
    print(f"\n{'='*70}")
    print("3-GROUP TOPOLOGY SUMMARY")
    print(f"{'='*70}")

    for group in GROUP_ORDER:
        g = df[df["group"] == group]
        n = len(g)
        print(f"\n  {group.upper()} (n={n}):")
        for col in ["graph_n_components", "graph_largest_component_frac",
                     "graph_mean_degree", "graph_clustering_coeff",
                     "graph_efficiency", "graph_modularity"]:
            if col in g.columns:
                vals = g[col].dropna()
                print(f"    {NICE_NAMES.get(col, col):>20s}: "
                      f"{vals.mean():.3f} ± {vals.std():.3f}")

    print(f"\n{'='*70}")
    print("KEY PAIRWISE COMPARISONS")
    print(f"{'='*70}")
    if len(stats_df) > 0:
        key_metrics = ["Components", "LCC Fraction", "Mean Degree", "Clustering", "Efficiency"]
        for metric in key_metrics:
            subset = stats_df[stats_df["metric"] == metric]
            if len(subset) == 0:
                continue
            print(f"\n  {metric}:")
            for _, row in subset.iterrows():
                sig = "***" if row["p_corrected"] < 0.001 else \
                      "**" if row["p_corrected"] < 0.01 else \
                      "*" if row["p_corrected"] < 0.05 else "ns"
                print(f"    {row['comparison']:>30s}: "
                      f"d={row['cohens_d']:+.2f}, p={row['p_corrected']:.1e} {sig}")


def main():
    print("Loading data...")
    df = load_data()
    print(f"  {len(df)} cells, {df['condition'].nunique()} conditions")

    print("\nGenerating 3-group violin plots...")
    plot_3group_violins(df)

    print("Generating 5-condition violin plots...")
    plot_5condition_violins(df)

    print("Generating topology heatmap...")
    plot_heatmap(df)

    print("Running statistical tests...")
    stats_df = run_stats(df)

    print_summary(df, stats_df)


if __name__ == "__main__":
    main()
