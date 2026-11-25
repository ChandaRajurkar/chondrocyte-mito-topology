"""
Per-cell feature extraction.

One row per segmented cell, joining nucleus + whole-cell + mitochondrial
descriptors. Units are pixels unless config.MICRONS_PER_PIXEL is set.

Feature groups (see config.py for scientific caveats):
  NUCLEUS  : area, perimeter, circularity, eccentricity, solidity,
             envelope irregularity, GLCM texture, DNA-content proxy
  CELL     : area(=2D 'volume'), elongation, eccentricity, solidity,
             DIC texture, nucleus:cytoplasm ratio
  MITO     : footprint area & density (mass), intensity proxy,
             form factor, aspect ratio, fragmentation index,
             skeleton length, branching index, stress-texture proxy
"""
import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology
from skimage.feature import graycomatrix, graycoprops
from skan import Skeleton, summarize

from . import config as C

PXUM = C.MICRONS_PER_PIXEL


def _scale_len(v):
    return v * PXUM if PXUM else v


def _scale_area(v):
    return v * PXUM ** 2 if PXUM else v


# ----------------------------------------------------------------------
def _glcm_texture(gray_u8, mask):
    """Haralick GLCM features inside a mask. Returns dict."""
    if mask.sum() < 10:
        return dict(contrast=np.nan, correlation=np.nan,
                    homogeneity=np.nan, energy=np.nan, entropy=np.nan)
    g = gray_u8.copy()
    g[~mask] = 0
    # 16-level quantisation for stable GLCM
    levels = 16
    gq = (g.astype(np.float32) / 256 * levels).astype(np.uint8)
    gq[gq >= levels] = levels - 1
    glcm = graycomatrix(gq, distances=[1], angles=[0, np.pi / 2],
                        levels=levels, symmetric=True, normed=True)
    p = glcm[:, :, 0, :].mean(axis=2)
    ent = -np.sum(p * np.log2(p + 1e-12))
    return dict(
        contrast=float(graycoprops(glcm, "contrast").mean()),
        correlation=float(graycoprops(glcm, "correlation").mean()),
        homogeneity=float(graycoprops(glcm, "homogeneity").mean()),
        energy=float(graycoprops(glcm, "energy").mean()),
        entropy=float(ent),
    )


def _shape(region):
    """Generic shape descriptors from a regionprops object."""
    area = region.area
    perim = region.perimeter if region.perimeter > 0 else np.nan
    circ = 4 * np.pi * area / (perim ** 2) if perim and perim > 0 else np.nan
    maj = region.axis_major_length
    minr = region.axis_minor_length
    elong = maj / minr if minr > 0 else np.nan
    return dict(area=area, perimeter=perim, circularity=circ,
                eccentricity=region.eccentricity, solidity=region.solidity,
                extent=region.extent, major=maj, minor=minr, elongation=elong)


# ----------------------------------------------------------------------
def nucleus_features(region, nuc_u8):
    s = _shape(region)
    # nuclear envelope irregularity: convex-perimeter deficit + boundary roughness
    convex_perim = measure.perimeter(region.image_convex) or np.nan
    env_irreg = (s["perimeter"] / convex_perim) if convex_perim and convex_perim > 0 else np.nan
    return {
        "nuc_area": _scale_area(s["area"]),
        "nuc_perimeter": _scale_len(s["perimeter"]),
        "nuc_circularity": s["circularity"],
        "nuc_eccentricity": s["eccentricity"],
        "nuc_solidity": s["solidity"],
        "nuc_extent": s["extent"],
        "nuc_elongation": s["elongation"],
        "nuc_envelope_irregularity": env_irreg,      # >1 = crenated/irregular envelope
        "nuc_mean_intensity": float(region.intensity_mean),
        "nuc_integrated_intensity": float(region.intensity_mean * s["area"]),  # DNA-content proxy
    }


def nucleus_texture(nuc_u8, mask):
    t = _glcm_texture(nuc_u8, mask)
    return {f"nuc_glcm_{k}": v for k, v in t.items()}


# ----------------------------------------------------------------------
def cell_features(region):
    s = _shape(region)
    return {
        "cell_area": _scale_area(s["area"]),          # 2D area (reported as 'volume' surrogate)
        "cell_perimeter": _scale_len(s["perimeter"]),
        "cell_circularity": s["circularity"],
        "cell_eccentricity": s["eccentricity"],
        "cell_solidity": s["solidity"],
        "cell_extent": s["extent"],
        "cell_elongation": s["elongation"],          # whole-cell elongation
    }


def cell_texture(dic_u8, mask):
    t = _glcm_texture(dic_u8, mask)
    return {f"cell_glcm_{k}": v for k, v in t.items()}


# ----------------------------------------------------------------------
def mito_features(cell_mask, mito_intensity, mito_binary):
    """Mitochondrial descriptors for one cell footprint."""
    sub = mito_binary & cell_mask
    cell_area = cell_mask.sum()
    out = {
        "mito_footprint_area": _scale_area(int(sub.sum())),
        "mito_density": float(sub.sum() / cell_area) if cell_area else np.nan,  # mass per cell
        "mito_intensity_proxy": float(mito_intensity[cell_mask].mean()) if cell_area else np.nan,  # NOT delta-Psi-m
        "mito_integrated_intensity": float(mito_intensity[sub].sum()),          # total mito 'mass'
    }
    # per-object morphology
    lab = measure.label(sub)
    regs = measure.regionprops(lab)
    n = len(regs)
    if n == 0:
        out.update(mito_count=0, mito_mean_object_area=np.nan,
                   mito_mean_form_factor=np.nan, mito_mean_aspect_ratio=np.nan,
                   mito_fragmentation_index=np.nan, mito_skeleton_length=np.nan,
                   mito_branches=np.nan, mito_branching_index=np.nan,
                   mito_stress_texture=np.nan)
        return out

    ffs, ars, areas = [], [], []
    for r in regs:
        a = r.area
        p = r.perimeter if r.perimeter > 0 else np.nan
        ffs.append((p ** 2) / (4 * np.pi * a) if p and a else np.nan)   # form factor (>=1, branchy=high)
        ars.append(r.axis_major_length / r.axis_minor_length if r.axis_minor_length > 0 else np.nan)
        areas.append(a)

    # skeleton / network length + branching via skan
    skel = morphology.skeletonize(sub)
    skel_len, n_branches = np.nan, np.nan
    if skel.sum() > 2:
        try:
            sk = Skeleton(skel)
            summ = summarize(sk, separator="_")
            skel_len = float(summ["branch_distance"].sum())
            n_branches = int(len(summ))
        except Exception:
            skel_len = float(skel.sum())
            n_branches = np.nan

    total_len = skel_len if skel_len and not np.isnan(skel_len) else max(sub.sum(), 1)
    out.update(
        mito_count=n,                                          # higher = more fragmented
        mito_mean_object_area=_scale_area(float(np.nanmean(areas))),
        mito_mean_form_factor=float(np.nanmean(ffs)),
        mito_mean_aspect_ratio=float(np.nanmean(ars)),
        mito_fragmentation_index=float(n / _scale_len(total_len)),  # objects per unit network length
        mito_skeleton_length=_scale_len(skel_len),
        mito_branches=n_branches,
        mito_branching_index=float(n_branches / n) if n_branches == n_branches else np.nan,
        mito_stress_texture=_glcm_texture(mito_intensity.astype(np.uint8), sub)["entropy"],  # NOT ROS
    )
    return out
