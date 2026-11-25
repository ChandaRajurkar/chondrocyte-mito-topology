"""
Generate a representative topology grid: one cell per condition,
showing the 4-panel step-by-step figure side-by-side for comparison.
Selects cells with matched node counts (~300-400) for fair comparison.
"""
import sys, os, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from skimage import io, morphology, measure
from skan import Skeleton, summarize
import networkx as nx
import pandas as pd

from pipeline import config as C

MASK_DIR = C.MASK_DIR
OUT_DIR = C.OUTPUT / "topology_viz"
ANALYSIS_DIR = C.OUTPUT / "graph_analysis"

CONDITIONS = C.CONDITIONS
CONDITION_GROUP = C.CONDITION_GROUP
COND_COLORS = {
    "DMSO": "#51cf66", "IL13": "#ffd43b", "TNFa": "#ff922b",
    "H2o2": "#ff6b6b", "bgal": "#e64980",
}
GROUP_LABELS = {
    "DMSO": "DMSO (control)", "IL13": "IL-13 (inflammation)",
    "TNFa": "TNF-α (inflammation)", "H2o2": "H₂O₂ (senescence)",
    "bgal": "SA-β-gal (senescence)",
}


def build_graph(skel):
    G = nx.Graph()
    if skel.sum() < 3:
        return G
    try:
        sk = Skeleton(skel)
        summ = summarize(sk, separator="_")
        for _, row in summ.iterrows():
            src = int(row.get("node_id_src", row.get("node-id-src", 0)))
            dst = int(row.get("node_id_dst", row.get("node-id-dst", 0)))
            dist = float(row.get("branch_distance", row.get("branch-distance", 1.0)))
            for nid in (src, dst):
                if nid not in G and nid < len(sk.coordinates):
                    y, x = int(sk.coordinates[nid, 0]), int(sk.coordinates[nid, 1])
                    G.add_node(nid, pos=(x, y))
            if src != dst and not G.has_edge(src, dst):
                G.add_edge(src, dst, weight=dist)
    except Exception:
        pass
    return G


def global_efficiency(G):
    if len(G) < 2:
        return 0
    n = len(G)
    eff_sum = 0.0
    for node in G.nodes():
        lengths = nx.single_source_shortest_path_length(G, node)
        for target, d in lengths.items():
            if d > 0:
                eff_sum += 1.0 / d
    return eff_sum / (n * (n - 1)) if n > 1 else 0


def main():
    # Load batch metrics to select representative cells
    csv_path = OUT_DIR / "topology_metrics_all_cells.csv"
    df = pd.read_csv(str(csv_path))
    
    # For each condition, select a cell with n_nodes ~300-400 and representative LCC
    # Sort by how close n_nodes is to 350
    df["node_dist"] = abs(df["n_nodes"] - 350)
    
    selected = {}
    for cond in CONDITIONS:
        cond_df = df[df["condition"] == cond].copy()
        if len(cond_df) == 0:
            continue
        
        # Get median LCC for this condition
        med_lcc = cond_df["lcc_frac"].median()
        
        # Score: prefer cells close to 350 nodes AND close to median LCC
        cond_df["score"] = cond_df["node_dist"] / 350.0 + abs(cond_df["lcc_frac"] - med_lcc) / max(med_lcc, 0.1)
        best = cond_df.sort_values("score").iloc[0]
        selected[cond] = best
        print(f"  {cond}: {best['field']} cell_{int(best['cell_id'])} "
              f"({int(best['n_nodes'])}n, {int(best['n_edges'])}e, "
              f"{int(best['n_components'])}comp, LCC={best['lcc_frac']:.2f})")
    
    # Now generate the combined grid figure
    # 5 rows (one per condition) × 4 columns (mask, skeleton, graph, components)
    fig, axes = plt.subplots(5, 4, figsize=(24, 30), facecolor="#0d1117")
    fig.suptitle("Representative Cell Topology: All 5 Conditions",
                 fontsize=22, fontweight="bold", color="white", y=0.98)
    
    for row_idx, cond in enumerate(CONDITIONS):
        if cond not in selected:
            continue
        
        info = selected[cond]
        field_name = info["field"]
        cell_id = int(info["cell_id"])
        accent = COND_COLORS.get(cond, "#adb5bd")
        
        # Load masks
        field_dir = MASK_DIR / cond / field_name
        cell_mask = io.imread(str(field_dir / "cell_mask.png"))
        mito_mask = io.imread(str(field_dir / "mito_mask.png"))
        if cell_mask.ndim == 3:
            cell_mask = cell_mask[:, :, 0]
        if mito_mask.ndim == 3:
            mito_mask = mito_mask[:, :, 0]
        
        cell_labels = measure.label(cell_mask > 0)
        props = measure.regionprops(cell_labels)
        
        if cell_id > len(props):
            continue
        
        p = props[cell_id - 1]
        single_cell = cell_labels == p.label
        mito = (mito_mask > 0) & single_cell
        skel = morphology.skeletonize(mito)
        G = build_graph(skel)
        pos = {n: G.nodes[n]["pos"] for n in G.nodes() if "pos" in G.nodes[n]}
        
        comps = list(nx.connected_components(G))
        n_nodes = len(G)
        n_edges = G.number_of_edges()
        n_comp = len(comps)
        lcc_frac = max(len(c) for c in comps) / n_nodes if n_nodes > 0 and comps else 0
        eff = global_efficiency(G)
        
        # Row label
        axes[row_idx, 0].set_ylabel(GROUP_LABELS.get(cond, cond),
                                     fontsize=14, fontweight="bold", color=accent,
                                     rotation=90, labelpad=20)
        
        titles = ["① Mito Mask", "② Skeleton", "③ Graph", "④ Components"]
        for j in range(4):
            ax = axes[row_idx, j]
            ax.set_facecolor("black")
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(titles[j], fontsize=13, fontweight="bold", color="#e0e0e0", pad=8)
            for spine in ax.spines.values():
                spine.set_color(accent)
                spine.set_linewidth(2)
        
        # Panel 1: Mito mask
        rgb = np.zeros((*mito.shape, 3), dtype=float)
        rgb[:, :, 0] = mito.astype(float) * 0.9
        rgb[:, :, 1] = mito.astype(float) * 0.15
        axes[row_idx, 0].imshow(rgb)
        
        # Panel 2: Skeleton
        skel_rgb = np.zeros((*skel.shape, 3), dtype=float)
        skel_rgb[:, :, 0] = mito.astype(float) * 0.12
        skel_rgb[:, :, 1] = skel.astype(float) * 0.9
        skel_rgb[:, :, 2] = skel.astype(float) * 0.3
        axes[row_idx, 1].imshow(skel_rgb)
        
        # Panel 3: Graph
        g_rgb = np.zeros((*skel.shape, 3), dtype=float)
        g_rgb[:, :, 0] = mito.astype(float) * 0.08
        g_rgb[:, :, 1] = skel.astype(float) * 0.15
        axes[row_idx, 2].imshow(g_rgb)
        for u, v in G.edges():
            if u in pos and v in pos:
                axes[row_idx, 2].plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                                      color="#22b8cf", linewidth=0.5, alpha=0.5)
        for n in pos:
            d = G.degree(n)
            c_node = "#74c0fc" if d <= 1 else "#ffd43b" if d <= 2 else "#ff6b6b"
            s_node = 2 if d <= 1 else 3 if d <= 2 else 6
            axes[row_idx, 2].plot(pos[n][0], pos[n][1], 'o', color=c_node,
                                  markersize=s_node, markeredgecolor="white", markeredgewidth=0.1)
        
        # Panel 4: Components
        axes[row_idx, 3].set_facecolor("black")
        cmap = plt.colormaps.get_cmap("tab20")
        for ci, comp in enumerate(comps):
            cc = cmap(ci % 20)[:3]
            sub = G.subgraph(comp)
            for u, v in sub.edges():
                if u in pos and v in pos:
                    axes[row_idx, 3].plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                                          color=cc, linewidth=1.2, alpha=0.8)
            for n in comp:
                if n in pos:
                    axes[row_idx, 3].plot(pos[n][0], pos[n][1], 'o', color=cc,
                                          markersize=3, markeredgecolor="white", markeredgewidth=0.1)
        axes[row_idx, 3].set_xlim(0, skel.shape[1])
        axes[row_idx, 3].set_ylim(skel.shape[0], 0)
        
        # Metrics overlay on component panel
        axes[row_idx, 3].text(0.03, 0.97,
            f"{n_nodes}n, {n_edges}e\n{n_comp} comp\nLCC={lcc_frac:.0%}\nEff={eff:.3f}",
            transform=axes[row_idx, 3].transAxes, fontsize=9, va="top", color="white",
            fontweight="bold", bbox=dict(facecolor="black", alpha=0.7, pad=3))
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = ANALYSIS_DIR / "topology_representative_grid.png"
    fig.savefig(str(out), dpi=600, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
