"""Figure S5: mitochondrial graph-topology architecture with a worked
example grid in the style of Figure 6 (dark background, one representative
cell per condition, four stages: mito mask, skeleton, graph, components).

Cells are chosen by rule from the canonical feature table: not touching
the field edge or a neighbour, node count near 350 and largest-component
fraction near the condition median (the Figure 6 rule), then re-segmented
from the raw field so the crop is tight around the cell.

Output: output/figures/arch_graph_topology.png
"""
import sys
import warnings

import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from skan import Skeleton, summarize
from skimage import measure, morphology

from common import CONDS, DATA, ROOT, save, plt

warnings.filterwarnings("ignore")
sys.path.insert(0, str(ROOT))
from pipeline import io_utils, segmentation  # noqa: E402

INK, INK2 = "#0b0b0b", "#52514e"
ACCENT = {"DMSO": "#51cf66", "IL13": "#ffd43b", "TNFa": "#ff922b", "H2o2": "#ff6b6b", "bgal": "#e64980"}
ROW_LABEL = {"DMSO": "DMSO (control)", "IL13": "IL-13 (inflammation)", "TNFa": "TNF-α (inflammation)",
             "H2o2": "H₂O₂ (senescence)", "bgal": "SA-β-gal (senescence)"}
C_IN, C_SK, C_GR, C_ME, C_MO = "#e3eefb", "#fbe9df", "#e0f5ec", "#fff3d6", "#ffffff"
E_IN, E_SK, E_GR, E_ME, E_MO = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#52514e"


def build_graph(skel):
    G = nx.Graph()
    if skel.sum() < 3:
        return G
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
    return G


# ---- representative cell per condition (Figure 6 rule, canonical ids) -----
_feat_path = ROOT / "changed_architecture" / "output" / "governance" / "features_with_folds.csv"
feat = pd.read_csv(_feat_path if _feat_path.exists() else DATA / "features_with_folds.csv")
feat["field"] = feat["crop_path"].str.extract(r"/(.+)_cell\d+\.png")[0]
feat["cell_id"] = feat["crop_path"].str.extract(r"_cell(\d+)\.png")[0].astype(int)
picks = {}
pick_meta = {}
for c in CONDS:
    d = feat[(feat.condition == c) & (~feat.touches_image_edge.astype(bool))
             & (~feat.touches_neighbor.astype(bool)) & feat.graph_n_nodes.notna()]
    if len(d) < 3:
        d = feat[(feat.condition == c) & feat.graph_n_nodes.notna()]
    med = d.graph_largest_component_frac.median()
    score = (abs(d.graph_n_nodes - 350) / 350.0
             + abs(d.graph_largest_component_frac - med) / max(med, 0.1))
    best = d.loc[score.idxmin()]
    picks[c] = (best.field, int(best.cell_id))
    pick_meta[c] = (int(best.graph_n_nodes), float(best.graph_largest_component_frac),
                    float(best.graph_efficiency) if "graph_efficiency" in best else 0.0,
                    int(best.graph_n_components) if "graph_n_components" in best else 0)
    print(c, picks[c], "nodes", best.graph_n_nodes, "lcc", round(best.graph_largest_component_frac, 2))


def example(cond, fname, cid):
    fdir = dict(io_utils.list_fields(cond))[fname]
    ch = io_utils.load_field(fname, fdir)
    seg = segmentation.segment_field(ch, method="watershed")
    cell = seg["cell"] == cid
    mito_key = "mito" if "mito" in seg else [k for k in seg if "mito" in k][0]
    mito = (seg[mito_key] > 0) & cell
    r = measure.regionprops(cell.astype(int))[0]
    y0, x0, y1, x1 = r.bbox
    pad = 8
    sl = (slice(max(0, y0 - pad), y1 + pad), slice(max(0, x0 - pad), x1 + pad))
    mito, cell = mito[sl], cell[sl]
    # embed in a square canvas so every panel has the same shape
    S = max(mito.shape)
    sq_m, sq_c = np.zeros((S, S), bool), np.zeros((S, S), bool)
    oy, ox = (S - mito.shape[0]) // 2, (S - mito.shape[1]) // 2
    sq_m[oy:oy + mito.shape[0], ox:ox + mito.shape[1]] = mito
    sq_c[oy:oy + cell.shape[0], ox:ox + cell.shape[1]] = cell
    mito, cell = sq_m, sq_c
    skel = morphology.skeletonize(mito)
    G = build_graph(skel)
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    return dict(mito=mito, cell=cell, skel=skel, G=G, comps=comps,
                n_obj=int(measure.label(mito).max()),
                eff=nx.global_efficiency(G) if len(G) > 1 else 0.0,
                lcc=len(comps[0]) / len(G) if len(G) else 0.0)


fig = plt.figure(figsize=(11.5, 17.5))
gs = fig.add_gridspec(2, 1, height_ratios=[5.0, 1.6], hspace=0.08, top=0.965, bottom=0.015,
                      left=0.05, right=0.99)
grid = gs[0].subgridspec(5, 4, wspace=0.04, hspace=0.08)
titles = ["① Mito mask", "② Skeleton", "③ Graph (orange = junction, blue = endpoint)", "④ Components"]

has_raw = all((ROOT / cond).is_dir() and dict(io_utils.list_fields(cond)).get(picks[cond][0]) for cond in CONDS)
for ri, cond in enumerate(CONDS):
    if not has_raw:
        n_nodes, lcc_v, eff_v, n_comp = pick_meta[cond]
        for pi in range(4):
            ax = fig.add_subplot(grid[ri, pi])
            ax.set_facecolor("#111317"); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor(ACCENT[cond]); s.set_linewidth(1.4)
            summary_txt = {
                0: f"Cell {picks[cond][0]} #{picks[cond][1]}\n(raw TIFF required)",
                1: f"Skeletonization\n(~{n_nodes} nodes)",
                2: f"Graph G=(V,E,W)\n{n_nodes} nodes",
                3: f"{n_comp} components\nLCC {100*lcc_v:.0f}% | eff {eff_v:.3f}",
            }[pi]
            ax.text(0.5, 0.5, summary_txt, transform=ax.transAxes, color="#cbd5e1",
                    ha="center", va="center", fontsize=6.5)
            if ri == 0:
                ax.set_title(titles[pi], fontsize=6.8, color=INK, loc="left")
            if pi == 0:
                ax.set_ylabel(ROW_LABEL[cond], fontsize=8, fontweight="bold", color=ACCENT[cond])
        continue
    ex = example(cond, *picks[cond])
    h, w = ex["mito"].shape
    for pi in range(4):
        ax = fig.add_subplot(grid[ri, pi])
        ax.set_facecolor("black"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(ACCENT[cond]); s.set_linewidth(1.4)
        bg = np.zeros((h, w, 3))
        if pi == 0:
            bg[ex["mito"]] = (1.0, 0.27, 0.23)
            ax.imshow(bg)
            ax.text(0.02, 0.97, f"{ex['n_obj']} objects", transform=ax.transAxes, color="white",
                    fontsize=6.5, va="top")
        elif pi == 1:
            bg[ex["skel"]] = (0.35, 0.95, 0.45)
            ax.imshow(bg)
            ax.text(0.02, 0.97, f"{int(ex['skel'].sum())} skeleton px", transform=ax.transAxes,
                    color="white", fontsize=6.5, va="top")
        else:
            ax.imshow(bg)
            G = ex["G"]; pos = nx.get_node_attributes(G, "pos")
            if pi == 2:
                for u, v in G.edges():
                    ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="#9ec5f4", lw=0.6)
                deg = dict(G.degree())
                for n, (x, y) in pos.items():
                    ax.plot(x, y, "o", ms=2.4 if deg[n] >= 3 else 1.5,
                            color="#ff8787" if deg[n] >= 3 else "#74c0fc", mec="none")
                ax.text(0.02, 0.97, f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges",
                        transform=ax.transAxes, color="white", fontsize=6.5, va="top")
            else:
                cmap = plt.get_cmap("tab20")
                for k, comp in enumerate(ex["comps"]):
                    col = cmap(k % 20)
                    for u, v in G.subgraph(comp).edges():
                        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=col, lw=0.8)
                    for n in comp:
                        ax.plot(pos[n][0], pos[n][1], "o", ms=1.7, color=col, mec="none")
                ax.text(0.02, 0.97, f"{len(ex['comps'])} components\nLCC {100 * ex['lcc']:.0f}%\n"
                        f"efficiency {ex['eff']:.3f}", transform=ax.transAxes, color="white",
                        fontsize=6.5, va="top", linespacing=1.3)
        if ri == 0:
            ax.set_title(titles[pi], fontsize=6.8, color=INK, loc="left")
        if pi == 0:
            ax.set_ylabel(ROW_LABEL[cond], fontsize=8, fontweight="bold", color=ACCENT[cond])
    print(cond, "nodes", ex["G"].number_of_nodes(), "components", len(ex["comps"]),
          "lcc", round(ex["lcc"], 2), "eff", round(ex["eff"], 3))

# ---------------- architecture block --------------------------------------
ax = fig.add_subplot(gs[1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")


def box(x, y, w, h, title, body, fc, ec, tfs=7.6, bfs=6.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=tfs, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 10, body, ha="center", va="top", fontsize=bfs, color="#1f1f1f",
            linespacing=1.3)


def arrow(x0, y0, x1, y1, color=INK2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", lw=1.1, color=color,
                                 mutation_scale=10))


box(0.5, 60, 18, 38, "Input per cell",
    "PK Mito Red channel\n× whole-cell watershed mask\n(top-hat + Li threshold)\n"
    "Computed on the exact mask,\nno fixed window, no crop", C_IN, E_IN)
box(21, 60, 18, 38, "Skeletonise",
    "Zhang–Suen thinning\n(skimage.morphology.skeletonize)\n1-px-wide medial lines\n"
    "Branch tracing with skan", C_SK, E_SK)
box(41.5, 60, 20, 38, "Graph formulation (NetworkX)",
    "V: junctions (degree ≥ 3) and\nendpoints (degree 1)\nE: skeleton branches\n"
    "w: branch path length (px)\nundirected, weighted; eligibility ≥ 3 nodes", C_GR, E_GR)
box(64, 60, 35.5, 38, "16 topology metrics + null models",
    "Fragmentation: n_nodes, n_edges, n_components, LCC fraction\n"
    "Connectivity: mean / max degree, density, assortativity\n"
    "Integration: avg path length (LCC), diameter, global efficiency,\nclustering, transitivity\n"
    "Organisation: modularity (greedy), max betweenness, small-world σ\n"
    "Nulls: Erdős–Rényi G(n,m) ×10 on the LCC; degree-preserving\ndouble-edge-swap ×5 (σ_rewired)",
    C_ME, E_ME, bfs=5.8)
arrow(18.5, 79, 21, 79); arrow(39, 79, 41.5, 79); arrow(61.5, 79, 64, 79)
box(0.5, 6, 31, 46, "a  Tabular route (interpretable)",
    "16 graph + 8 spatial mito–nucleus descriptors\nper cell, joined to the 72-feature table\n"
    "→ Random Forest / MLP (field-grouped 5-fold)\n→ SHAP attribution\n"
    "→ three-group Kruskal–Wallis (control /\ninflammation / senescence), BH-FDR,\n"
    "Cohen's d, field-bootstrap 95% CIs", C_MO, E_GR)
box(34.5, 6, 31, 46, "b  Graph neural network route",
    "Node features: [degree, local intensity,\nis_leaf, is_junction]; edge attr: length\n"
    "GAT: 2 × GATConv(32, 4 heads) + ELU\nGCN: 3 × GCNConv(64) + BatchNorm\nGraphSAGE: mean aggregation\n"
    "global mean ⊕ max pooling → MLP → 5 classes\n1,018 graphs, field-grouped hold-out", C_MO, E_MO)
box(68.5, 6, 31, 46, "c  Per-cell topology score",
    "Frozen 3-component score:\n+ fragmentation index, − global efficiency,\n− perinuclear density\n"
    "(direction-signed robust z, constants\nfrozen from this experiment)\n"
    "→ external validation and donor\npower simulation", C_MO, E_ME)
arrow(68, 60, 24, 52); arrow(50, 60, 50, 52); arrow(84, 60, 84, 52)
ax.text(50, 0.5, "Outputs: senescence-specific network collapse (components ↑, LCC ↓, efficiency ↓, σ ↓) "
        "with inflammation at control levels; graph-only classification; topology score for anchoring studies",
        ha="center", fontsize=6.3, color=INK2)
fig.suptitle("Mitochondrial network graph-topology architecture: worked example and pipeline",
             fontsize=10, fontweight="bold", color=INK, y=0.995)
save(fig, "arch_graph_topology.png")
