"""
Stage 2a — Per-field illumination / background normalization (review A5).

Condition is confounded with well and imaging session, so classifiers can
learn per-well illumination artifacts instead of biology. Before any
segmentation or feature extraction, every field is normalized the same way:

  fluorescence channels (mito, nuc):
      large-Gaussian background subtraction -> clip at 0 ->
      robust percentile rescale (0.5-99.5) to 0..255
  DIC:
      flat-field correction (subtract large Gaussian) ->
      robust percentile rescale (1-99) to 0..255

This removes field-to-field offsets and gain differences while preserving
within-field morphology. Intensity features downstream are therefore
relative (rank-preserving within field), which is the honest reading of
8-bit exported renders anyway.
"""
import numpy as np
from skimage import filters

BG_SIGMA_FLUOR = 50.0
BG_SIGMA_DIC = 40.0


def _rescale(img, plo, phi):
    lo, hi = np.percentile(img, (plo, phi))
    if hi - lo < 1e-6:
        return np.zeros_like(img, dtype=np.float32)
    out = (img - lo) / (hi - lo)
    return (np.clip(out, 0, 1) * 255.0).astype(np.float32)


def _norm_fluor(img):
    img = img.astype(np.float32)
    if img.max() <= 0:
        return np.zeros_like(img)
    bg = filters.gaussian(img, BG_SIGMA_FLUOR, preserve_range=True)
    corr = np.clip(img - bg, 0, None)
    if corr.max() <= 0:
        return np.zeros_like(img)
    return _rescale(corr, 0.5, 99.5)


def _norm_dic(img):
    img = img.astype(np.float32)
    if img.max() <= 0:
        return np.zeros_like(img)
    flat = img - filters.gaussian(img, BG_SIGMA_DIC, preserve_range=True)
    return _rescale(flat, 1, 99)


def normalize_field(ch):
    """Return a new channel dict with per-field normalized images."""
    return {
        "mito": _norm_fluor(ch["mito"]),
        "nuc": _norm_fluor(ch["nuc"]),
        "dic": _norm_dic(ch["dic"]),
        "shape": ch["shape"],
    }
