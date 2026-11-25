"""
Custom (non-Cellpose) segmentation pipeline.

A fully deterministic, transparent classical pipeline:
  * nucleus  : Hoechst -> smoothing -> Otsu -> distance-watershed split
  * mitochondria : PK Mito Red -> white tophat -> Otsu/Li -> clean
  * whole cell : nucleus-seeded watershed over a DIC+mito foreground map

This is chosen deliberately over a learned model: there are no
ground-truth annotation masks and n=1 biological replicate, so a
trainable deep segmenter cannot be validated. Every step here is
inspectable and reproducible. If annotations become available the same
feature code can sit on top of a learned mask instead.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage import filters, morphology, segmentation, measure, exposure, util

from . import config as C


# ----------------------------------------------------------------------
def segment_nuclei(nuc):
    """Return integer label image of nuclei from the Hoechst channel."""
    img = filters.gaussian(nuc, sigma=C.NUC_GAUSS_SIGMA, preserve_range=True)
    if img.max() <= 0:
        return np.zeros(nuc.shape, dtype=np.int32)
    # robust contrast stretch then Otsu
    img = exposure.rescale_intensity(img, in_range=tuple(np.percentile(img, (1, 99.5))))
    thr = filters.threshold_otsu(img)
    bw = img > thr
    bw = morphology.remove_small_objects(bw, C.NUC_MIN_AREA)
    bw = ndi.binary_fill_holes(bw)
    bw = morphology.binary_opening(bw, morphology.disk(2))

    # split touching nuclei by distance-transform watershed
    dist = ndi.distance_transform_edt(bw)
    coords = morphology.local_maxima(filters.gaussian(dist, 2), allow_borders=False)
    markers = ndi.label(coords & bw)[0]
    if markers.max() == 0:
        markers = ndi.label(bw)[0]
    labels = segmentation.watershed(-dist, markers, mask=bw)

    # size filter
    out = np.zeros_like(labels)
    nid = 0
    for r in measure.regionprops(labels):
        if C.NUC_MIN_AREA <= r.area <= C.NUC_MAX_AREA:
            nid += 1
            out[labels == r.label] = nid
    return out.astype(np.int32)


# ----------------------------------------------------------------------
def segment_mito(mito):
    """Return binary mask of mitochondrial signal from PK Mito Red channel."""
    if mito.max() <= 0:
        return np.zeros(mito.shape, bool)
    th = morphology.white_tophat(mito, morphology.disk(C.MITO_TOPHAT_RADIUS))
    th = filters.gaussian(th, 0.8, preserve_range=True)
    pos = th[th > 0]
    if pos.size < 50:
        return np.zeros(mito.shape, bool)
    thr = filters.threshold_li(th)
    bw = th > thr
    bw = morphology.remove_small_objects(bw, C.MITO_MIN_OBJ)
    return bw


# ----------------------------------------------------------------------
def _local_std(img, size):
    """Local standard deviation (texture) at a given window size."""
    m = ndi.uniform_filter(img, size)
    s = ndi.uniform_filter(img * img, size)
    return np.sqrt(np.maximum(s - m * m, 0))


def _foreground_map(dic, mito, tex_w=None, grad_w=None):
    """
    DIC-aware cell-foreground probability.

    The pale chondrocyte lamellae are very low-contrast in DIC, so a single
    local-variance threshold misses them and the cell collapses onto the
    bright mitochondrial core. We therefore (1) flat-field correct the DIC
    to remove illumination drift, (2) combine multi-scale local texture and
    gradient magnitude (DIC edges are directional), and (3) weight DIC
    strongly so faint cytoplasm is retained, unioned with the mito signal.
    tex_w/grad_w let the DIC contributions be tuned against ground truth.
    """
    tex_w = C.CELL_TEX_W if tex_w is None else tex_w
    grad_w = C.CELL_GRAD_W if grad_w is None else grad_w
    d = exposure.rescale_intensity(dic.astype(float), out_range=(0, 1))
    flat = d - filters.gaussian(d, 40)                      # flat-field
    grad = exposure.rescale_intensity(filters.sobel(filters.gaussian(d, 1.5)),
                                      out_range=(0, 1))
    tex = exposure.rescale_intensity(
        np.maximum(_local_std(flat, 9), _local_std(flat, 21)), out_range=(0, 1))
    m = exposure.rescale_intensity(filters.gaussian(mito, 2, preserve_range=True),
                                   out_range=(0, 1))
    fg = np.maximum.reduce([tex_w * tex, grad_w * grad, m])
    return filters.gaussian(fg, 2)


def segment_cells(dic, mito, nuc_labels, thresh_factor=None,
                  close_radius=None, tex_w=None, grad_w=None):
    """
    Whole-cell label image via nucleus-seeded watershed over the DIC/mito
    foreground map. Each cell inherits its nucleus label id; the border
    between contacting cells is the watershed ridge equidistant between
    their nuclei (see README for the overlap-handling rationale).

    Parameters default to config values but can be overridden so they can be
    tuned against manual masks (see pipeline/tune_watershed.py).
    """
    thresh_factor = C.CELL_FG_THRESH_FACTOR if thresh_factor is None else thresh_factor
    close_radius = C.CELL_CLOSE_RADIUS if close_radius is None else close_radius
    fg = _foreground_map(dic, mito, tex_w=tex_w, grad_w=grad_w)
    if fg.max() <= 0 or nuc_labels.max() == 0:
        return np.zeros(dic.shape, dtype=np.int32)
    # low threshold catches faint cytoplasm; aggressive closing fills lamellae
    thr = filters.threshold_otsu(fg) * thresh_factor
    mask = fg > thr
    mask = morphology.binary_closing(mask, morphology.disk(int(close_radius)))
    mask = ndi.binary_fill_holes(mask)
    mask = morphology.remove_small_objects(mask, C.CELL_MIN_AREA)
    mask |= nuc_labels > 0          # nuclei are always foreground

    cells = segmentation.watershed(-fg, markers=nuc_labels, mask=mask)
    return cells.astype(np.int32)


def contact_flags(cell_labels):
    """
    Per-cell adjacency/edge info for honest overlap handling.

    Returns dict: label -> (n_neighbors, touches_neighbor, touches_edge).
    Two cells are neighbours if their masks become adjacent after a small
    dilation (i.e. they share a watershed border).
    """
    H, W = cell_labels.shape
    out = {}
    labels = [l for l in np.unique(cell_labels) if l != 0]
    for l in labels:
        m = cell_labels == l
        ring = morphology.binary_dilation(m, morphology.disk(3)) & ~m
        neigh = set(np.unique(cell_labels[ring])) - {0, l}
        ys, xs = np.where(m)
        edge = bool(ys.min() == 0 or xs.min() == 0 or ys.max() == H - 1 or xs.max() == W - 1)
        out[l] = (len(neigh), len(neigh) > 0, edge)
    return out


# ----------------------------------------------------------------------
_CELLPOSE_MODEL = None


def _get_cellpose():
    global _CELLPOSE_MODEL
    if _CELLPOSE_MODEL is None:
        from cellpose import models
        try:
            import torch
            use_gpu = torch.cuda.is_available()      # auto-use GPU when present
        except Exception:
            use_gpu = False
        print(f"[cellpose] gpu={use_gpu}")
        for kw in ({}, {"model_type": "cyto3"}):
            try:
                _CELLPOSE_MODEL = models.CellposeModel(gpu=use_gpu, **kw); break
            except Exception:
                continue
    return _CELLPOSE_MODEL


def segment_cells_cellpose(dic, nuc, nuc_labels):
    """
    Cellpose cell masks, RELABELLED to share ids with our nucleus labels so
    the downstream feature join (one nucleus per cell) stays consistent.
    A Cellpose cell is assigned the id of the nucleus it most overlaps; cells
    with no nucleus are dropped.
    """
    model = _get_cellpose()
    rgb = np.stack([dic, nuc, np.zeros_like(dic)], -1).astype(np.float32)
    masks = None
    for kwargs in ({"channels": [1, 2], "diameter": C.CELLPOSE_DIAMETER},
                   {"diameter": C.CELLPOSE_DIAMETER}, {}):
        try:
            masks = np.asarray(model.eval(rgb, **kwargs)[0]).astype(np.int32); break
        except TypeError:
            continue
    if masks is None:
        return np.zeros(dic.shape, np.int32)
    out = np.zeros_like(masks)
    for cp_id in [i for i in np.unique(masks) if i != 0]:
        cm = masks == cp_id
        overlap = nuc_labels[cm]
        overlap = overlap[overlap > 0]
        if overlap.size == 0:
            continue                              # cell without a nucleus -> drop
        nid = np.bincount(overlap).argmax()       # nucleus with most overlap
        out[cm] = nid
    return out.astype(np.int32)


def segment_field(channels, method=None):
    """Run all three segmenters. Returns dict of label/mask images.
    method: 'watershed' (default) or 'cellpose' for the cell step."""
    method = method or C.SEG_METHOD
    nuc_labels = segment_nuclei(channels["nuc"])
    mito_mask = segment_mito(channels["mito"])
    if method == "cellpose":
        cell_labels = segment_cells_cellpose(channels["dic"], channels["nuc"], nuc_labels)
    else:
        cell_labels = segment_cells(channels["dic"], channels["mito"], nuc_labels)
    return {"nuc": nuc_labels, "mito": mito_mask, "cell": cell_labels}
