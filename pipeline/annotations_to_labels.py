"""
Convert manually-drawn COLOURED OUTLINES (one colour per cell, drawn on the
DIC image and saved as JPG) into filled INSTANCE LABEL masks.

The user traced each cell with a distinct hue. JPG compression anti-aliases
the lines, so we (1) detect coloured (high-saturation) pixels, (2) cluster
them by hue into distinct cells, (3) bridge small JPG gaps, and (4) fill
each closed outline. Cells whose outline runs to the image edge are closed
against the frame border.

Run:
    python -m pipeline.annotations_to_labels
Then inspect output/seg_eval/labelcheck_*.png and, if faithful, run
    python -m pipeline.annotation_eval

Outputs:
    annotations/<condition>/<field>.png     integer instance label masks
    output/seg_eval/labelcheck_<cond>_<field>.png   outline vs filled overlay
"""
import glob
import os
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage as ndi
from skimage import color, morphology, measure, segmentation

from . import config as C

warnings.filterwarnings("ignore")
ANN = C.ROOT / "annotations"
OUT = C.OUTPUT / "seg_eval"

FIELD2COND = {}   # filled at runtime


def _map_conditions():
    for f in glob.glob(str(ANN / "*.jpg")):
        field = os.path.basename(f).replace("_c2.jpg", "").replace(".jpg", "")
        for cond in C.CONDITIONS:
            if (C.ROOT / cond / field).is_dir():
                FIELD2COND[f] = (cond, field)
                break


def _hue_clusters(hue_deg, drawn, n_bins=36, min_frac=0.01):
    """Group drawn pixels into colour clusters by contiguous runs of
    populated hue bins (circular, so red at 350-10 deg stays one cluster)."""
    hues = hue_deg[drawn]
    hist, _ = np.histogram(hues, bins=n_bins, range=(0, 360))
    pop = hist > min_frac * len(hues)
    if not pop.any():
        return []
    # contiguous circular runs of populated bins
    runs, i = [], 0
    pop2 = np.concatenate([pop, pop])           # double for wrap
    seen = np.zeros(n_bins, bool)
    b = 0
    while b < n_bins:
        if pop[b] and not seen[b]:
            j = b
            while pop2[j] and (j - b) < n_bins:
                seen[j % n_bins] = True
                j += 1
            lo, hi = b * (360 / n_bins), j * (360 / n_bins)
            runs.append((lo, hi))
            b = j
        else:
            b += 1
    return runs


def outlines_to_instances(rgb, min_cell_area=300, thick_px=6):
    """
    Return (instance_label_image, n_open_outlines) from an RGB annotation
    where each cell is painted a distinct solid colour (filled) — open thin
    outlines are detected and skipped.
    """
    hsv = color.rgb2hsv(rgb / 255.0)
    Hh, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    drawn = (S > 0.30) & (V > 0.12)             # coloured (vs grey DIC bg)
    drawn = morphology.remove_small_objects(drawn, 8)
    H_img, W_img = rgb.shape[:2]
    if drawn.sum() < 20:
        return np.zeros((H_img, W_img), np.int32), 0

    hue_deg = (Hh * 360).astype(int) % 360
    labels = np.zeros((H_img, W_img), np.int32)
    cid, open_outlines = 0, 0
    for lo, hi in _hue_clusters(hue_deg, drawn):
        if hi <= 360:
            sel = (hue_deg >= lo) & (hue_deg < hi)
        else:                                   # wrapped run
            sel = (hue_deg >= lo) | (hue_deg < (hi - 360))
        region = drawn & sel
        region = morphology.binary_closing(region, morphology.disk(3))
        region = ndi.binary_fill_holes(region)
        if region.sum() < min_cell_area:
            continue
        # FILLED vs OUTLINE by stroke thickness (max distance transform).
        # robust to spindly cell shapes (unlike solidity).
        thickness = ndi.distance_transform_edt(region).max()
        if thickness < thick_px:                # thin curve -> open outline
            open_outlines += 1
            continue
        # split a colour into separate touching-free components if any
        lab = measure.label(region)
        for r in measure.regionprops(lab):
            if r.area >= min_cell_area:
                cid += 1
                labels[lab == r.label] = cid
    return labels, open_outlines


def _fill_outline(line):
    """Fill the interior of a (possibly edge-touching) outline."""
    h, w = line.shape
    # frame the image so flood-fill from outside can't leak through edge gaps
    framed = np.zeros((h + 2, w + 2), bool)
    framed[1:-1, 1:-1] = line
    framed[0, :] = framed[-1, :] = framed[:, 0] = framed[:, -1] = True
    # outside = everything reachable from a corner-adjacent background pixel
    bg = ~framed
    outside = segmentation.flood(bg, (0, 0), connectivity=1) if bg[0, 0] else \
        np.zeros_like(bg)
    if not bg[0, 0]:
        # corner is on the frame; seed just inside
        seed = np.argwhere(bg)
        outside = segmentation.flood(bg, tuple(seed[0])) if len(seed) else bg
    interior = (~outside) & (~framed)          # inside the outline, excluding line
    full = interior | framed
    full = ndi.binary_fill_holes(full)
    return full[1:-1, 1:-1]


def main():
    _map_conditions()
    OUT.mkdir(parents=True, exist_ok=True)
    if not FIELD2COND:
        print(f"No *_c2.jpg outline files in {ANN}")
        return
    for path, (cond, field) in sorted(FIELD2COND.items()):
        rgb = np.asarray(Image.open(path).convert("RGB"))
        lab, open_outlines = outlines_to_instances(rgb)
        ncell = len([x for x in np.unique(lab) if x != 0])
        flag = f"  [!! {open_outlines} OPEN outline(s) skipped]" if open_outlines else ""
        # save instance mask where annotation_eval expects it
        outdir = ANN / cond
        outdir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(lab.astype(np.uint8)).save(outdir / f"{field}.png")

        # verification overlay: original outline vs filled instances
        fig, ax = plt.subplots(1, 2, figsize=(10, 5))
        ax[0].imshow(rgb); ax[0].set_title("your outlines"); ax[0].axis("off")
        ax[1].imshow(color.label2rgb(lab, bg_label=0))
        ax[1].set_title(f"filled instances (n={ncell})"); ax[1].axis("off")
        fig.tight_layout()
        fig.savefig(OUT / f"labelcheck_{cond}_{field}.png", dpi=120)
        plt.close(fig)
        print(f"{cond}/{field}: {ncell} filled cells{flag}")
    print(f"\nVerify the conversions in {OUT}/labelcheck_*.png before evaluating.")
    print("If many OPEN outlines were skipped, re-annotate as FILLED masks "
          "(paint each cell's interior a distinct solid colour, save as PNG).")


if __name__ == "__main__":
    main()
