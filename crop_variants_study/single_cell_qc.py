"""
One-cell-per-crop quality control for the canonical 1054 cells.

Problem: the crop audit found 2.4 cells per (unmasked) crop, and separately
the segmentation can MERGE two touching cells into one mask. Because the
cell watershed is nucleus-seeded, a merge happens when nucleus segmentation
fuses two nuclei into one seed. This script therefore scores every
canonical cell's NUCLEUS for evidence of fusion, plus mask-level sanity
checks, and writes a per-cell QC table that downstream training can filter
on.

Caveat carried from output/multinucleation: senescent cells can be
genuinely multinucleated, and 2D imaging cannot fully separate a true
binucleate cell from two merged cells. QC flags are therefore used for a
SENSITIVITY ANALYSIS (train with vs without flagged cells), not silent
deletion.

Per-cell metrics:
  nuc_area, nuc_solidity          fused nuclei are large and non-convex
  n_nuc_peaks                     distance-transform maxima inside the
                                  nucleus mask (>=2 suggests fusion); same
                                  criterion family the watershed itself uses
  n_extra_nuclei_in_cell          other nuclei whose centroid falls inside
                                  this cell's mask (engulfed neighbour)
Flags (per-condition robust thresholds):
  flag_fused_nucleus   n_nuc_peaks >= 2 or nuc_area > median + 3*1.4826*MAD
  flag_low_solidity    nuc_solidity < 0.85
  flag_extra_nucleus   n_extra_nuclei_in_cell >= 1
  qc_single            none of the above

Run:  python crop_variants_study/single_cell_qc.py
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import measure
from skimage.feature import peak_local_max

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import io_utils, segmentation          # noqa: E402
from changed_architecture import config as C          # noqa: E402

warnings.filterwarnings("ignore")

MANIFEST = ROOT / "data" / "canonical_manifest.csv"
OUT = Path(__file__).resolve().parent / "canonical_qc.csv"
PEAK_MIN_DISTANCE = 10      # px; conservative: peaks closer than a typical
                            # nucleus radius are not counted as two nuclei
SOLIDITY_MIN = 0.85
AREA_MAD_K = 3.0


def nucleus_peaks(nuc_mask):
    if nuc_mask.sum() < 20:
        return 1
    dist = ndi.distance_transform_edt(nuc_mask)
    peaks = peak_local_max(dist, min_distance=PEAK_MIN_DISTANCE,
                           threshold_abs=3.0, labels=nuc_mask)
    return max(1, len(peaks))


def main():
    man = pd.read_csv(MANIFEST)
    field_dirs = {cond: dict(io_utils.list_fields(cond)) for cond in C.CONDITIONS}

    rows = []
    t0 = time.time()
    for cond in C.CONDITIONS:
        sub = man[man.condition == cond]
        for fname in sub["field"].unique():
            fdir = field_dirs[cond].get(fname)
            if fdir is None:
                continue
            ch = io_utils.load_field(fname, fdir)
            if ch is None:
                continue
            seg = segmentation.segment_field(ch, method="watershed")
            nuc_lab, cell_lab = seg["nuc"], seg["cell"]
            nuc_centroids = {r.label: tuple(int(v) for v in r.centroid)
                             for r in measure.regionprops(nuc_lab)}
            for cid in sub[sub.field == fname]["cell_id"]:
                nuc_mask = nuc_lab == cid
                cell_mask = cell_lab == cid
                if not nuc_mask.any() or not cell_mask.any():
                    continue
                reg = measure.regionprops(nuc_mask.astype(np.uint8))[0]
                extra = sum(1 for lb, (cy, cx) in nuc_centroids.items()
                            if lb != cid and cell_mask[cy, cx])
                rows.append({
                    "condition": cond, "field": fname, "cell_id": cid,
                    "nuc_area": int(nuc_mask.sum()),
                    "nuc_solidity": round(float(reg.solidity), 4),
                    "n_nuc_peaks": nucleus_peaks(nuc_mask),
                    "n_extra_nuclei_in_cell": extra,
                })
        print(f"  {cond} done ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    # per-condition robust nucleus-area threshold
    thr = {}
    for cond, g in df.groupby("condition"):
        med = g["nuc_area"].median()
        mad = (g["nuc_area"] - med).abs().median()
        thr[cond] = med + AREA_MAD_K * 1.4826 * mad
    df["area_thr"] = df["condition"].map(thr).round(0)
    df["flag_fused_nucleus"] = ((df["n_nuc_peaks"] >= 2) |
                                (df["nuc_area"] > df["area_thr"]))
    df["flag_low_solidity"] = df["nuc_solidity"] < SOLIDITY_MIN
    df["flag_extra_nucleus"] = df["n_extra_nuclei_in_cell"] >= 1
    df["qc_single"] = ~(df["flag_fused_nucleus"] | df["flag_low_solidity"]
                        | df["flag_extra_nucleus"])
    df.to_csv(OUT, index=False)

    print(f"\n{len(df)} cells scored -> {OUT}\n")
    summ = df.groupby("condition").agg(
        n=("qc_single", "size"),
        pct_qc_single=("qc_single", lambda s: round(100 * s.mean(), 1)),
        pct_fused=("flag_fused_nucleus", lambda s: round(100 * s.mean(), 1)),
        pct_low_solidity=("flag_low_solidity", lambda s: round(100 * s.mean(), 1)),
        pct_extra_nuc=("flag_extra_nucleus", lambda s: round(100 * s.mean(), 1)),
    )
    print(summ.to_string())


if __name__ == "__main__":
    main()
