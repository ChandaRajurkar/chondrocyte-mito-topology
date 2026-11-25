"""
Batch topology step-by-step visualization for ALL cells.

Generates a 4-panel figure per cell:
  ① Mito Binary Mask  ② Skeleton  ③ Graph Overlay  ④ Connected Components

Output: output/topology_viz/<condition>/<field_name>/cell_<N>.png
Also saves a summary CSV with per-cell topology metrics.
"""
import sys, os, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from skimage import io, morphology, measure
from skimage.segmentation import find_boundaries
from skan import Skeleton, summarize
import networkx as nx
import pandas as pd

from pipeline import config as C

MASK_DIR = C.MASK_DIR
OUT_DIR = C.OUTPUT / "topology_viz"
CONDITIONS = C.CONDITIONS
CONDITION_GROUP = C.CONDITION_GROUP

GROUP_COLORS = {
    "control": "#51cf66",
    "inflammation": "#ffd43b",
    "senescence": "#ff6b6b",
}
COND_COLORS = {
    "DMSO": "#51cf66",
    "IL13": "#ffd43b",
    "TNFa": "#ff922b",
    "H2o2": "#ff6b6b",
    "bgal": "#e64980",
}


def build_graph(skel):
    """Build NetworkX graph from skeleton."""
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
    """Compute global efficiency of graph."""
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


def compute_metrics(G):
    """Compute topology metrics from graph."""
    if len(G) < 3:
        return {
            "n_nodes": len(G), "n_edges": G.number_of_edges(),
            "n_components": 0, "lcc_frac": 0, "mean_degree": 0,
            "clustering": 0, "efficiency": 0, "modularity": np.nan,
        }
    comps = list(nx.connected_components(G))
    n_nodes = len(G)
    lcc_size = max(len(c) for c in comps) if comps else 0

    m = {
        "n_nodes": n_nodes,
        "n_edges": G.number_of_edges(),
        "n_components": len(comps),
        "lcc_frac": lcc_size / n_nodes if n_nodes > 0 else 0,
        "mean_degree": np.mean([d for _, d in G.degree()]),
        "clustering": nx.average_clustering(G) if n_nodes >= 3 else 0,
        "efficiency": global_efficiency(G),
    }

    if n_nodes >= 4 and G.number_of_edges() >= 2:
        try:
            communities = nx.community.greedy_modularity_communities(G)
            m["modularity"] = nx.community.modularity(G, communities)
        except Exception:
            m["modularity"] = np.nan
    else:
        m["modularity"] = np.nan

    return m


def draw_cell_figure(mito, skel, G, metrics, condition, field_name, cell_id, accent, out_path):
    """Draw the 4-panel step-by-step figure for one cell."""
    pos = {n: G.nodes[n]["pos"] for n in G.nodes() if "pos" in G.nodes[n]}
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), facecolor="#0d1117")

    titles = ["① Mito Mask", "② Skeleton", "③ Graph", "④ Components"]
    for j, t in enumerate(titles):
        axes[j].set_title(t, fontsize=10, fontweight="bold", color="#e0e0e0", pad=6)
        axes[j].set_xticks([])
        axes[j].set_yticks([])

    fig.suptitle(f"{condition} — {field_name} — Cell {cell_id}",
                 fontsize=12, fontweight="bold", color=accent, y=1.02)

    # Panel 1: Mito mask
    rgb = np.zeros((*mito.shape, 3), dtype=float)
    rgb[:, :, 0] = mito.astype(float) * 0.9
    rgb[:, :, 1] = mito.astype(float) * 0.15
    axes[0].imshow(rgb)
    obj_count = measure.label(mito).max()
    axes[0].text(0.03, 0.97, f"{obj_count} obj\n{mito.sum():,} px",
                 transform=axes[0].transAxes, fontsize=8, va="top", color="white",
                 fontweight="bold", bbox=dict(facecolor="black", alpha=0.7, pad=2))

    # Panel 2: Skeleton
    skel_rgb = np.zeros((*skel.shape, 3), dtype=float)
    skel_rgb[:, :, 0] = mito.astype(float) * 0.12
    skel_rgb[:, :, 1] = skel.astype(float) * 0.9
    skel_rgb[:, :, 2] = skel.astype(float) * 0.3
    axes[1].imshow(skel_rgb)
    axes[1].text(0.03, 0.97, f"Skel: {skel.sum():,} px",
                 transform=axes[1].transAxes, fontsize=8, va="top", color="white",
                 fontweight="bold", bbox=dict(facecolor="black", alpha=0.7, pad=2))

    # Panel 3: Graph overlay
    g_rgb = np.zeros((*skel.shape, 3), dtype=float)
    g_rgb[:, :, 0] = mito.astype(float) * 0.08
    g_rgb[:, :, 1] = skel.astype(float) * 0.15
    axes[2].imshow(g_rgb)
    for u, v in G.edges():
        if u in pos and v in pos:
            axes[2].plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                         color="#22b8cf", linewidth=0.5, alpha=0.5)
    for n in pos:
        d = G.degree(n)
        if d <= 1:
            c, s = "#74c0fc", 2
        elif d <= 2:
            c, s = "#ffd43b", 3
        else:
            c, s = "#ff6b6b", 6
        axes[2].plot(pos[n][0], pos[n][1], 'o', color=c, markersize=s,
                     markeredgecolor="white", markeredgewidth=0.1)
    axes[2].text(0.03, 0.97, f"{metrics['n_nodes']}n, {metrics['n_edges']}e",
                 transform=axes[2].transAxes, fontsize=8, va="top", color="white",
                 fontweight="bold", bbox=dict(facecolor="black", alpha=0.7, pad=2))

    # Panel 4: Connected components
    axes[3].set_facecolor("black")
    comps = list(nx.connected_components(G))
    cmap = plt.colormaps.get_cmap("tab20")
    for ci, comp in enumerate(comps):
        cc = cmap(ci % 20)[:3]
        sub = G.subgraph(comp)
        for u, v in sub.edges():
            if u in pos and v in pos:
                axes[3].plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                             color=cc, linewidth=1.2, alpha=0.8)
        for n in comp:
            if n in pos:
                axes[3].plot(pos[n][0], pos[n][1], 'o', color=cc, markersize=3,
                             markeredgecolor="white", markeredgewidth=0.1)
    axes[3].set_xlim(0, skel.shape[1])
    axes[3].set_ylim(skel.shape[0], 0)
    lcc = metrics["lcc_frac"]
    axes[3].text(0.03, 0.97,
                 f"{metrics['n_components']} comp\nLCC={lcc:.0%}\nEff={metrics['efficiency']:.3f}",
                 transform=axes[3].transAxes, fontsize=8, va="top", color="white",
                 fontweight="bold", bbox=dict(facecolor="black", alpha=0.7, pad=2))

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close(fig)


def process_field(condition, field_dir, all_rows):
    """Process all cells in a single field."""
    mito_path = field_dir / "mito_mask.png"
    cell_path = field_dir / "cell_mask.png"
    nuc_path = field_dir / "nucleus_mask.png"
    if not all(p.exists() for p in [mito_path, cell_path, nuc_path]):
        return 0

    cell_mask = io.imread(str(cell_path))
    mito_mask = io.imread(str(mito_path))
    if cell_mask.ndim == 3:
        cell_mask = cell_mask[:, :, 0]
    if mito_mask.ndim == 3:
        mito_mask = mito_mask[:, :, 0]

    cell_labels = measure.label(cell_mask > 0)
    props = measure.regionprops(cell_labels)
    accent = COND_COLORS.get(condition, "#adb5bd")
    count = 0

    for ci, p in enumerate(props, 1):
        single_cell = cell_labels == p.label
        mito_in_cell = (mito_mask > 0) & single_cell
        if mito_in_cell.sum() < 20:
            continue

        skel = morphology.skeletonize(mito_in_cell)
        G = build_graph(skel)
        metrics = compute_metrics(G)

        out_path = OUT_DIR / condition / field_dir.name / f"cell_{ci}.png"
        draw_cell_figure(mito_in_cell, skel, G, metrics, condition,
                         field_dir.name, ci, accent, out_path)

        row = {
            "condition": condition,
            "group": CONDITION_GROUP.get(condition, "unknown"),
            "field": field_dir.name,
            "cell_id": ci,
            "cell_area": p.area,
            "mito_px": int(mito_in_cell.sum()),
            "skel_px": int(skel.sum()),
        }
        row.update(metrics)
        all_rows.append(row)
        count += 1

    return count


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load existing CSV for resume
    csv_path = OUT_DIR / "topology_metrics_all_cells.csv"
    if csv_path.exists():
        existing_df = pd.read_csv(str(csv_path))
        existing_keys = set(
            existing_df.apply(
                lambda r: f"{r['condition']}|{r['field']}|{r['cell_id']}", axis=1
            )
        )
        all_rows = existing_df.to_dict("records")
        print(f"  Resuming: {len(existing_keys)} cells already processed")
    else:
        existing_keys = set()
        all_rows = []

    total_cells = 0
    new_cells = 0

    for condition in CONDITIONS:
        cond_dir = MASK_DIR / condition
        if not cond_dir.exists():
            print(f"  SKIP {condition}: directory not found")
            continue

        fields = sorted([d for d in cond_dir.iterdir() if d.is_dir()])
        print(f"\n{'='*60}")
        print(f"  {condition} ({CONDITION_GROUP.get(condition, '?')}): {len(fields)} fields")
        print(f"{'='*60}")

        cond_cells = 0
        cond_new = 0
        for fi, field_dir in enumerate(fields):
            # Check which cells need processing in this field
            mito_path = field_dir / "mito_mask.png"
            cell_path = field_dir / "cell_mask.png"
            nuc_path = field_dir / "nucleus_mask.png"
            if not all(p.exists() for p in [mito_path, cell_path, nuc_path]):
                continue

            cell_mask = io.imread(str(cell_path))
            mito_mask = io.imread(str(mito_path))
            if cell_mask.ndim == 3:
                cell_mask = cell_mask[:, :, 0]
            if mito_mask.ndim == 3:
                mito_mask = mito_mask[:, :, 0]

            cell_labels = measure.label(cell_mask > 0)
            props = measure.regionprops(cell_labels)
            accent = COND_COLORS.get(condition, "#adb5bd")

            for ci, p in enumerate(props, 1):
                key = f"{condition}|{field_dir.name}|{ci}"
                out_path = OUT_DIR / condition / field_dir.name / f"cell_{ci}.png"
                if key in existing_keys and out_path.exists():
                    cond_cells += 1
                    continue  # Skip already processed

                single_cell = cell_labels == p.label
                mito_in_cell = (mito_mask > 0) & single_cell
                if mito_in_cell.sum() < 20:
                    continue

                skel = morphology.skeletonize(mito_in_cell)
                G = build_graph(skel)
                metrics = compute_metrics(G)

                draw_cell_figure(mito_in_cell, skel, G, metrics, condition,
                                 field_dir.name, ci, accent, out_path)

                row = {
                    "condition": condition,
                    "group": CONDITION_GROUP.get(condition, "unknown"),
                    "field": field_dir.name,
                    "cell_id": ci,
                    "cell_area": p.area,
                    "mito_px": int(mito_in_cell.sum()),
                    "skel_px": int(skel.sum()),
                }
                row.update(metrics)
                all_rows.append(row)
                cond_cells += 1
                cond_new += 1

            if (fi + 1) % 10 == 0:
                print(f"    ... {fi+1}/{len(fields)} fields, {cond_cells} cells ({cond_new} new)")

        total_cells += cond_cells
        new_cells += cond_new
        print(f"  {condition}: {cond_cells} cells total ({cond_new} new)")

    # Save summary CSV
    df = pd.DataFrame(all_rows)
    df.to_csv(str(csv_path), index=False)
    print(f"\n{'='*60}")
    print(f"DONE: {total_cells} cells total ({new_cells} new) in {time.time()-t0:.0f}s")
    print(f"Figures: {OUT_DIR}")
    print(f"Metrics: {csv_path}")

    # Print per-group summary
    if len(df) > 0:
        print(f"\n{'='*60}")
        print("PER-GROUP TOPOLOGY SUMMARY")
        print(f"{'='*60}")
        for group in ["control", "inflammation", "senescence"]:
            g = df[df["group"] == group]
            if len(g) == 0:
                continue
            print(f"\n  {group.upper()} (n={len(g)}):")
            for col in ["n_nodes", "n_edges", "n_components", "lcc_frac",
                         "mean_degree", "clustering", "efficiency", "modularity"]:
                if col in g.columns:
                    vals = g[col].dropna()
                    print(f"    {col:>20s}: {vals.mean():8.3f} ± {vals.std():7.3f}  "
                          f"(med={vals.median():.3f})")


if __name__ == "__main__":
    main()

