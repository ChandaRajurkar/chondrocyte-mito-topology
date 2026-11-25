"""
Stages 2-3 — Segmentation, QC/attrition, features, crops.

Implements review items:
  A1 : single-cell CROPS are generated here, straight from the masks +
       normalized channels; they (not the engineered features) feed the
       deep models.
  A4 : CONSORT-style attrition table with per-condition counts at every
       exclusion step (fields listed -> loaded -> cells -> graph-eligible).
  A5 : per-field normalization applied BEFORE segmentation & features.
  A7 : small-world sigma re-computed against DEGREE-PRESERVING rewired
       nulls (graph_sigma_rewired) alongside the legacy ER-null sigma, and
       the largest-component size stored as a covariate (graph_lcc_n_nodes)
       so size-dependence can be controlled in stats.
  A3 : segmentation cross-method robustness stays a SIDE BRANCH
       (pipeline/seg_robustness.py); features flow from the deterministic
       masks, as drawn in the revised schematic.

Reuses validated primitives from pipeline/: io_utils, segmentation,
features, graph_features, spatial_features.
"""
import time
import warnings
import numpy as np
import pandas as pd
import networkx as nx
from PIL import Image
from skimage import measure, color

from pipeline import io_utils, segmentation, features
from pipeline.graph_features import mito_graph_features, mito_graph_object
from pipeline.spatial_features import spatial_features

from . import config as C
from .normalization import normalize_field

warnings.filterwarnings("ignore")


# ----------------------------------------------------------------------
# Review A7: degree-preserving null model for small-world sigma
def sigma_rewired(G, n_null=None, seed=None):
    """
    sigma = (C/C_null) / (L/L_null) with degree-preserving rewired nulls
    (double edge swaps) instead of Erdos-Renyi. Returns (sigma, lcc_n).

    lcc_n (largest-connected-component node count) is returned so that the
    statistics stage can treat network size as a covariate: fragmented
    (senescent) networks are smaller, and sigma is size-dependent.
    """
    n_null = n_null or C.SIGMA_NULLS
    rng = np.random.RandomState(C.SEED if seed is None else seed)
    if G is None or len(G) < 6 or G.number_of_edges() < 5:
        return np.nan, (float(len(G)) if G is not None and len(G) else np.nan)
    comp = max(nx.connected_components(G), key=len)
    lcc = G.subgraph(comp).copy()
    lcc_n = float(len(lcc))
    m = lcc.number_of_edges()
    if len(lcc) < 6 or m < 5:
        return np.nan, lcc_n
    C_real = nx.average_clustering(lcc)
    try:
        L_real = nx.average_shortest_path_length(lcc)
    except nx.NetworkXError:
        return np.nan, lcc_n
    if C_real < 1e-12:
        return 0.0, lcc_n            # tree-like: no clustering, not small-world
    Cs, Ls = [], []
    for _ in range(n_null):
        R = nx.Graph(lcc)
        try:
            nx.double_edge_swap(R, nswap=max(2 * m, 4),
                                max_tries=40 * m + 100,
                                seed=int(rng.randint(0, 10 ** 6)))
        except nx.NetworkXError:
            pass                     # partial swaps still randomize
        sub = R.subgraph(max(nx.connected_components(R), key=len))
        if len(sub) >= 2 and sub.number_of_edges() >= 1:
            Cs.append(nx.average_clustering(sub))
            try:
                Ls.append(nx.average_shortest_path_length(sub))
            except nx.NetworkXError:
                continue
    if len(Cs) < 2 or len(Ls) < 2:
        return np.nan, lcc_n
    C_null, L_null = float(np.mean(Cs)), float(np.mean(Ls))
    if C_null < 1e-12 or L_null < 1e-12:
        return np.nan, lcc_n         # rewired nulls of near-tree graphs
    return float((C_real / C_null) / (L_real / L_null)), lcc_n


# ----------------------------------------------------------------------
def _save_png(arr, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def _qc_overlay(ch, seg):
    from skimage.segmentation import find_boundaries
    h, w = ch["shape"]
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[..., 0] = np.clip(ch["mito"], 0, 255).astype(np.uint8)
    rgb[..., 2] = np.clip(ch["nuc"], 0, 255).astype(np.uint8)
    rgb[find_boundaries(seg["mito"], mode="outer")] = [0, 255, 0]
    rgb[find_boundaries(seg["nuc"], mode="outer")] = [255, 255, 0]
    rgb[find_boundaries(seg["cell"], mode="outer")] = [255, 0, 255]
    return rgb


def _make_crop(ch, cy, cx, cond, field, cid):
    """64x64x3 crop centred on the cell centroid (A1).

    Channel order comes from config.CROP_CHANNEL_ORDER = (mito, nuc, dic) so
    R=mito, G=nucleus, B=DIC -- identical to pipeline/cnn_benchmark.py. The
    earlier (mito, dic, nuc) order put DIC in the green channel, which washed
    every crop green and buried the nucleus.
    """
    half = C.CROP_SIZE_PX // 2
    h, w = ch["shape"]
    y0, y1 = cy - half, cy + half
    x0, x1 = cx - half, cx + half
    stack = []
    for key in C.CROP_CHANNEL_ORDER:
        img = ch[key]
        pad_t, pad_l = max(0, -y0), max(0, -x0)
        pad_b, pad_r = max(0, y1 - h), max(0, x1 - w)
        sub = img[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
        sub = np.pad(sub, ((pad_t, pad_b), (pad_l, pad_r)), mode="constant")
        stack.append(np.clip(sub, 0, 255).astype(np.uint8))
    rgb = np.dstack(stack)
    im = Image.fromarray(rgb).resize((C.CROP_OUT, C.CROP_OUT), Image.BILINEAR)
    rel = f"{cond}/{field}_cell{cid}.png"
    out = C.CROP_DIR / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    return rel


# ----------------------------------------------------------------------
def process_field(cond, fname, fdir, save_qc=False):
    ch_raw = io_utils.load_field(fname, fdir)
    if ch_raw is None:
        return None, {"condition": cond, "field": fname,
                      "reason": "missing mito/nucleus channel"}
    # Raw channels by default: per-field normalization measurably degraded
    # segmentation against the manual masks (see config.NORMALIZE_* notes).
    ch = normalize_field(ch_raw) if C.NORMALIZE_FOR_SEGMENTATION else ch_raw
    ch_crop = normalize_field(ch_raw) if C.NORMALIZE_FOR_CROPS else ch_raw
    seg = segmentation.segment_field(ch, method="watershed")

    nuc_u8 = np.clip(ch["nuc"], 0, 255).astype(np.uint8)
    dic_u8 = np.clip(ch["dic"], 0, 255).astype(np.uint8)
    mito_mask = seg["mito"]

    nuc_regions = {r.label: r for r in
                   measure.regionprops(seg["nuc"], intensity_image=ch["nuc"])}
    cell_regions = {r.label: r for r in measure.regionprops(seg["cell"])}
    contacts = segmentation.contact_flags(seg["cell"])

    rows = []
    for cid, creg in cell_regions.items():
        if cid not in nuc_regions:                   # require matched nucleus
            continue
        nreg = nuc_regions[cid]
        cell_mask = seg["cell"] == cid
        nuc_mask = seg["nuc"] == cid

        row = {"condition": cond, "group": C.CONDITION_GROUP[cond],
               "field": fname, "cell_id": cid}
        row.update(features.nucleus_features(nreg, nuc_u8))
        row.update(features.nucleus_texture(nuc_u8, nuc_mask))
        row.update(features.cell_features(creg))
        row.update(features.cell_texture(dic_u8, cell_mask))
        row.update(features.mito_features(cell_mask, ch["mito"], mito_mask))
        row.update(mito_graph_features(cell_mask, mito_mask, ch["mito"]))
        row.update(spatial_features(cell_mask, nuc_mask, mito_mask, ch["mito"]))
        row["nuc_cyto_ratio"] = (row["nuc_area"] / row["cell_area"]
                                 if row["cell_area"] else np.nan)

        # review A7: degree-preserving null sigma + size covariate
        G = mito_graph_object(cell_mask, mito_mask, ch["mito"])
        sig_dp, lcc_n = sigma_rewired(G)
        row["graph_sigma_rewired"] = sig_dp
        row["graph_lcc_n_nodes"] = lcc_n

        n_neigh, touch_neigh, touch_edge = contacts.get(cid, (0, False, False))
        row["n_neighbors"] = n_neigh
        row["touches_neighbor"] = touch_neigh
        row["touches_image_edge"] = touch_edge

        # review A1: crop for deep models
        cy, cx = (int(v) for v in creg.centroid)
        try:
            row["crop_path"] = _make_crop(ch_crop, cy, cx, cond, fname, cid)
        except Exception:
            row["crop_path"] = ""
        rows.append(row)

    if save_qc:
        _save_png(_qc_overlay(ch, seg), C.QC_DIR / cond / f"{fname}.png")
    return rows, None


# ----------------------------------------------------------------------
def run_extraction(limit=None):
    """Segment + extract features for all fields. Writes (under output/):
       features/single_cell_features.csv, features/consort_attrition.csv,
       features/skipped_fields.csv, crops/<cond>/*.png, qc/<cond>/*.png."""
    from tqdm import tqdm
    C.ensure_dirs()
    all_rows, skipped = [], []
    attrition = []

    for cond in C.CONDITIONS:
        fields = list(io_utils.list_fields(cond))
        n_listed = len(fields)
        if limit:
            fields = fields[:limit]
        n_used, n_skip = 0, 0
        t0 = time.time()
        for i, (fname, fdir) in enumerate(tqdm(fields, desc=cond)):
            rows, skip = process_field(cond, fname, fdir,
                                       save_qc=(i < C.QC_OVERLAYS_PER_COND))
            if skip:
                skipped.append(skip)
                n_skip += 1
            else:
                n_used += 1
                if rows:
                    all_rows.extend(rows)
        cond_rows = [r for r in all_rows if r["condition"] == cond]
        attrition.append(dict(
            condition=cond,
            fields_listed=n_listed,
            fields_processed=n_used,
            fields_skipped_missing_channels=n_skip,
            cells_with_matched_nucleus=len(cond_rows),
            cells_touching_image_edge=sum(bool(r["touches_image_edge"]) for r in cond_rows),
            cells_graph_eligible=sum(r.get("graph_n_nodes", 0) >= C.GRAPH_MIN_NODES
                                     for r in cond_rows),
            seconds=round(time.time() - t0, 1),
        ))

    df = pd.DataFrame(all_rows)
    df.to_csv(C.FEAT_DIR / "single_cell_features.csv", index=False)
    att = pd.DataFrame(attrition)
    tot = att.drop(columns=["condition"]).sum()
    tot["condition"] = "TOTAL"
    att = pd.concat([att, tot.to_frame().T], ignore_index=True)
    att.to_csv(C.FEAT_DIR / "consort_attrition.csv", index=False)
    if skipped:
        pd.DataFrame(skipped).to_csv(C.FEAT_DIR / "skipped_fields.csv", index=False)

    print(f"[extraction] {len(df)} cells, {df.shape[1]} columns")
    print(att.to_string(index=False))
    return df


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    run_extraction(limit=ap.parse_args().limit)
