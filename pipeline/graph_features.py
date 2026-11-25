"""
Mitochondrial network graph-theoretic features.

Converts per-cell skeletonised mitochondria into a NetworkX graph and extracts
topology features that quantify network connectivity, small-world-ness,
modularity, and fragmentation — properties inaccessible to standard
morphometric pipelines (CellProfiler, MiNA).

The key biological hypothesis: healthy cells have small-world mitochondrial
networks (clustered + efficient); senescence fragments them into disconnected
modules; inflammation hyper-connects them.

Dependencies: numpy, scipy, skimage, skan, networkx
"""
import numpy as np
from scipy import ndimage as ndi
from skimage import morphology, measure
from skan import Skeleton, summarize

try:
    import networkx as nx
    HAS_NX = True
except ImportError:
    HAS_NX = False

from . import config as C

PXUM = C.MICRONS_PER_PIXEL

_NAN_FEATURES = dict(
    graph_n_nodes=0,
    graph_n_edges=0,
    graph_n_components=0,
    graph_largest_component_frac=np.nan,
    graph_mean_degree=np.nan,
    graph_max_degree=np.nan,
    graph_density=np.nan,
    graph_clustering_coeff=np.nan,
    graph_avg_shortest_path=np.nan,
    graph_diameter=np.nan,
    graph_small_world_sigma=np.nan,
    graph_assortativity=np.nan,
    graph_modularity=np.nan,
    graph_betweenness_max=np.nan,
    graph_transitivity=np.nan,
    graph_efficiency=np.nan,
)


def _skeleton_to_graph(skeleton_mask, intensity_image=None):
    """
    Convert a binary skeleton mask into a NetworkX graph.

    Nodes = junction pixels (degree ≥ 3) and endpoint pixels (degree == 1).
    Edges = skeleton branches connecting pairs of nodes.
    Edge weight = branch length in pixels (or µm if calibrated).

    Parameters
    ----------
    skeleton_mask : 2D bool array
        Skeletonised mitochondrial binary mask for one cell.
    intensity_image : 2D array, optional
        Mito intensity image for node/edge intensity attributes.

    Returns
    -------
    G : networkx.Graph or None
        The mitochondrial network graph.  None if skeleton is too small.
    """
    if not HAS_NX:
        return None
    if skeleton_mask.sum() < 3:
        return None

    try:
        sk = Skeleton(skeleton_mask)
        summ = summarize(sk, separator="_")
    except Exception:
        return None

    if len(summ) == 0:
        return None

    G = nx.Graph()

    # skan identifies branch endpoints as (node-id-src, node-id-dst, branch-type)
    # Columns from skan: node_id_src, node_id_dst, branch_distance, branch_type
    for _, row in summ.iterrows():
        src = int(row.get("node_id_src", row.get("node-id-src", 0)))
        dst = int(row.get("node_id_dst", row.get("node-id-dst", 0)))
        dist = float(row.get("branch_distance", row.get("branch-distance", 1.0)))

        # Scale to physical units if available
        if PXUM:
            dist *= PXUM

        # Add nodes (with attributes if we have intensity data)
        for nid in (src, dst):
            if nid not in G:
                G.add_node(nid)

        # Self-loops (isolated cycles) — skip but count the node
        if src == dst:
            continue

        # Add edge with branch length as weight
        if G.has_edge(src, dst):
            # Multiple branches between same nodes — keep the shorter one
            if dist < G[src][dst]["weight"]:
                G[src][dst]["weight"] = dist
        else:
            G.add_edge(src, dst, weight=dist)

    # Add node intensity attributes if available
    if intensity_image is not None and len(G) > 0:
        coords = sk.coordinates  # shape (N, 2), each row is (y, x)
        for nid in G.nodes():
            if nid < len(coords):
                y, x = int(coords[nid, 0]), int(coords[nid, 1])
                y = np.clip(y, 0, intensity_image.shape[0] - 1)
                x = np.clip(x, 0, intensity_image.shape[1] - 1)
                r = 2  # small radius for local intensity
                y0, y1 = max(0, y - r), min(intensity_image.shape[0], y + r + 1)
                x0, x1 = max(0, x - r), min(intensity_image.shape[1], x + r + 1)
                G.nodes[nid]["intensity"] = float(
                    intensity_image[y0:y1, x0:x1].mean()
                )

    return G if len(G) > 0 else None


def _small_world_sigma(G, niter=10, seed=42):
    """
    Compute small-world sigma: σ = (C/C_rand) / (L/L_rand).

    σ > 1 indicates small-world topology.
    σ ≈ 1 indicates random topology.
    σ < 1 or undefined indicates fragmented/disconnected topology.

    Uses global efficiency (1/d) instead of raw path length to handle
    disconnected graphs gracefully. Works on the largest connected
    component if it has ≥6 nodes.
    """
    if len(G) < 6 or G.number_of_edges() < 5:
        return np.nan

    # Work on the largest connected component
    components = sorted(nx.connected_components(G), key=len, reverse=True)
    lcc = G.subgraph(components[0]).copy()

    if len(lcc) < 6 or lcc.number_of_edges() < 5:
        return np.nan

    C_real = nx.average_clustering(lcc)
    try:
        L_real = nx.average_shortest_path_length(lcc)
    except nx.NetworkXError:
        return np.nan

    if C_real < 1e-12:
        return 0.0  # no clustering = not small-world

    # Generate equivalent random graphs and average
    # Use more iterations and don't require connectivity
    C_rands, L_rands = [], []
    rng = np.random.RandomState(seed)
    n = len(lcc)
    m = lcc.number_of_edges()

    for _ in range(niter * 3):  # try more to get enough connected ones
        R = nx.gnm_random_graph(n, m, seed=rng.randint(0, 100000))
        if nx.is_connected(R):
            C_rands.append(nx.average_clustering(R))
            try:
                L_rands.append(nx.average_shortest_path_length(R))
            except nx.NetworkXError:
                continue
        if len(C_rands) >= niter:
            break

    if len(C_rands) < 2 or len(L_rands) < 2:
        # Fallback: use theoretical random graph values
        # For Erdos-Renyi: C_rand ≈ p = 2m/(n(n-1)), L_rand ≈ ln(n)/ln(np)
        p = 2.0 * m / (n * (n - 1)) if n > 1 else 0
        C_rand = p
        if p > 0 and n > 1:
            np_val = n * p
            L_rand = np.log(n) / np.log(max(np_val, 1.01))
        else:
            return np.nan
    else:
        C_rand = np.mean(C_rands)
        L_rand = np.mean(L_rands)

    if C_rand < 1e-12 or L_rand < 1e-12:
        return np.nan

    sigma = (C_real / C_rand) / (L_real / L_rand)
    return float(sigma)


def _global_efficiency(G):
    """
    Global efficiency: mean of 1/d(i,j) over all pairs.
    Handles disconnected graphs (infinite distance → 0 contribution).
    """
    if len(G) < 2:
        return np.nan

    n = len(G)
    eff_sum = 0.0
    for node in G.nodes():
        lengths = nx.single_source_shortest_path_length(G, node)
        for target, d in lengths.items():
            if d > 0:
                eff_sum += 1.0 / d

    return float(eff_sum / (n * (n - 1))) if n > 1 else np.nan


def _modularity(G):
    """
    Compute modularity using greedy community detection.
    High modularity = network has clear sub-communities (modular structure).
    """
    if len(G) < 4 or G.number_of_edges() < 2:
        return np.nan

    try:
        communities = nx.community.greedy_modularity_communities(G)
        return float(nx.community.modularity(G, communities))
    except Exception:
        return np.nan


def mito_graph_features(cell_mask, mito_binary, mito_intensity=None):
    """
    Extract graph-theoretic features from the mitochondrial network
    within a single cell.

    Parameters
    ----------
    cell_mask : 2D bool array
        Binary mask of the cell footprint.
    mito_binary : 2D bool array
        Binary mask of all mitochondria (full image).
    mito_intensity : 2D array, optional
        Mitochondrial intensity image for node attributes.

    Returns
    -------
    dict : Feature name → value.  All keys prefixed with 'graph_'.
    """
    if not HAS_NX:
        return _NAN_FEATURES.copy()

    # Restrict to this cell's mitochondria
    sub = mito_binary & cell_mask

    if sub.sum() < 5:
        return _NAN_FEATURES.copy()

    # Skeletonise
    skel = morphology.skeletonize(sub)
    if skel.sum() < 3:
        return _NAN_FEATURES.copy()

    # Crop intensity to cell region if provided
    intensity_crop = None
    if mito_intensity is not None:
        intensity_crop = mito_intensity.copy()
        intensity_crop[~cell_mask] = 0

    # Build graph
    G = _skeleton_to_graph(skel, intensity_crop)
    if G is None or len(G) == 0:
        return _NAN_FEATURES.copy()

    # --- Core topology features ---
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    components = list(nx.connected_components(G))
    n_components = len(components)

    # Largest connected component fraction
    lcc_size = max(len(c) for c in components) if components else 0
    lcc_frac = lcc_size / n_nodes if n_nodes > 0 else np.nan

    # Degree statistics
    degrees = [d for _, d in G.degree()]
    mean_degree = float(np.mean(degrees)) if degrees else np.nan
    max_degree = float(np.max(degrees)) if degrees else np.nan

    # Graph density
    density = nx.density(G)

    # Clustering coefficient (average)
    clustering = nx.average_clustering(G) if n_nodes >= 3 else np.nan

    # Average shortest path length (on largest component only)
    avg_path = np.nan
    diameter = np.nan
    if n_components > 0:
        lcc_nodes = max(components, key=len)
        lcc_sub = G.subgraph(lcc_nodes)
        if len(lcc_sub) >= 2:
            try:
                avg_path = float(nx.average_shortest_path_length(lcc_sub))
                diameter = float(nx.diameter(lcc_sub))
            except nx.NetworkXError:
                pass

    # Small-world sigma
    sigma = _small_world_sigma(G)

    # Assortativity (degree correlation)
    assortativity = np.nan
    if n_edges >= 2:
        try:
            assortativity = float(nx.degree_assortativity_coefficient(G))
        except (nx.NetworkXError, ValueError):
            pass

    # Modularity
    mod = _modularity(G)

    # Betweenness centrality (max — identifies bottleneck nodes)
    betw_max = np.nan
    if n_nodes >= 3 and n_edges >= 2:
        try:
            betw = nx.betweenness_centrality(G)
            betw_max = float(max(betw.values()))
        except Exception:
            pass

    # Transitivity (ratio of triangles)
    transitivity = nx.transitivity(G) if n_nodes >= 3 else np.nan

    # Global efficiency
    efficiency = _global_efficiency(G)

    return dict(
        graph_n_nodes=n_nodes,
        graph_n_edges=n_edges,
        graph_n_components=n_components,
        graph_largest_component_frac=float(lcc_frac),
        graph_mean_degree=float(mean_degree),
        graph_max_degree=float(max_degree),
        graph_density=float(density),
        graph_clustering_coeff=float(clustering),
        graph_avg_shortest_path=float(avg_path),
        graph_diameter=float(diameter),
        graph_small_world_sigma=float(sigma),
        graph_assortativity=float(assortativity),
        graph_modularity=float(mod),
        graph_betweenness_max=float(betw_max),
        graph_transitivity=float(transitivity),
        graph_efficiency=float(efficiency),
    )


def mito_graph_object(cell_mask, mito_binary, mito_intensity=None):
    """
    Return the raw NetworkX graph for a cell (for visualization/GNN use).

    Returns None if the graph cannot be built.
    """
    if not HAS_NX:
        return None

    sub = mito_binary & cell_mask
    if sub.sum() < 5:
        return None

    skel = morphology.skeletonize(sub)
    if skel.sum() < 3:
        return None

    intensity_crop = None
    if mito_intensity is not None:
        intensity_crop = mito_intensity.copy()
        intensity_crop[~cell_mask] = 0

    return _skeleton_to_graph(skel, intensity_crop)
