"""
Crop-variant generator for the cropping-strategy benchmark.

Motivation: protocol v2 (256 px, hard-zero mask) fixed the audit's defects,
but "hard mask" is one point in the design space the single-cell profiling
literature actually uses. This script generates the competing strategies
from the SAME raw images, SAME deterministic segmentation and SAME canonical
cells/folds, so a model comparison across variants isolates the cropping
policy and nothing else.

Variants (all 256 px window, stored native, centred on the cell centroid):
  unmasked  no masking at all (DeepProfiler-style context crop) -- isolates
            the masking factor against hardmask at matched window/resolution
  softmask  background and neighbours attenuated to 25% instead of zeroed
            (keeps faint context, removes most neighbour signal)
  mask4ch   hard-zero mask AND the dilated binary mask saved as a 4th
            channel (RGBA png), letting the network see the cell boundary
            explicitly
The hard-mask variant is NOT regenerated: it already exists as
data/crops_v2 (protocol v2) and is reused by the benchmark.

Outputs:
  data/crop_variants/<variant>/<cond>/<field>_cell<cid>.png
  data/crop_variants/manifest_<variant>.csv

Run:  python -m changed_architecture.make_crop_variants [--limit-fields N]
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from PIL import Image
from skimage import measure
from skimage.morphology import binary_dilation, disk

from pipeline import io_utils, segmentation

from . import config as C

warnings.filterwarnings("ignore")

WINDOW = C.CROP_V2_WINDOW
DILATE = C.CROP_V2_MASK_DILATE_PX
SOFT_BG = 0.25

VAR_DIR = C.DATA_DIR / "crop_variants"
V1_MANIFEST = C.DATA_DIR / "canonical_manifest.csv"
VARIANTS = ("unmasked", "softmask", "mask4ch")


def crop_window(img, cy, cx, h, w):
    half = WINDOW // 2
    y0, y1, x0, x1 = cy - half, cy + half, cx - half, cx + half
    out = np.zeros((WINDOW, WINDOW), img.dtype)
    yy0, yy1 = max(0, y0), min(h, y1)
    xx0, xx1 = max(0, x0), min(w, x1)
    out[yy0 - y0:yy0 - y0 + (yy1 - yy0),
        xx0 - x0:xx0 - x0 + (xx1 - xx0)] = img[yy0:yy1, xx0:xx1]
    return out


def process_field(cond, fname, fdir, wanted, selem):
    ch = io_utils.load_field(fname, fdir)
    if ch is None:
        return [], list(wanted)
    seg = segmentation.segment_field(ch, method="watershed")
    cells = seg["cell"]
    h, w = ch["shape"]
    regions = {r.label: r for r in measure.regionprops(cells)}

    rows, missing = [], []
    for cid in wanted:
        if cid not in regions:
            missing.append(cid)
            continue
        cy, cx = (int(v) for v in regions[cid].centroid)
        cell_win = crop_window(cells, cy, cx, h, w)
        mask = binary_dilation(cell_win == cid, selem)

        raw = [np.clip(crop_window(ch[k], cy, cx, h, w), 0, 255).astype(np.uint8)
               for k in C.CROP_CHANNEL_ORDER]
        rel = f"{cond}/{fname}_cell{cid}.png"

        for variant in VARIANTS:
            if variant == "unmasked":
                rgb = np.dstack(raw)
            elif variant == "softmask":
                soft = [np.where(mask, c, (c * SOFT_BG)).astype(np.uint8)
                        for c in raw]
                rgb = np.dstack(soft)
            else:  # mask4ch: hard mask + mask as alpha channel
                hard = [np.where(mask, c, 0).astype(np.uint8) for c in raw]
                rgb = np.dstack(hard + [(mask * 255).astype(np.uint8)])
            out = VAR_DIR / variant / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb).save(out)
        rows.append({"condition": cond, "field": fname, "cell_id": cid,
                     "crop_path": rel})
    return rows, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-fields", type=int, default=None)
    args = ap.parse_args()

    man = pd.read_csv(V1_MANIFEST)
    selem = disk(DILATE)
    field_dirs = {cond: dict(io_utils.list_fields(cond)) for cond in C.CONDITIONS}

    all_rows, n_missing = [], 0
    t0 = time.time()
    for cond in C.CONDITIONS:
        sub = man[man.condition == cond]
        fields = list(sub["field"].unique())
        if args.limit_fields:
            fields = fields[:args.limit_fields]
        for fname in fields:
            fdir = field_dirs[cond].get(fname)
            if fdir is None:
                continue
            wanted = sub[sub.field == fname]["cell_id"].tolist()
            rows, missing = process_field(cond, fname, fdir, wanted, selem)
            all_rows.extend(rows)
            n_missing += len(missing)
        print(f"  {cond} done ({time.time() - t0:.0f}s)")

    out = man.drop(columns=["crop_path"]).merge(
        pd.DataFrame(all_rows), on=["condition", "field", "cell_id"],
        how="inner", validate="1:1")
    for variant in VARIANTS:
        out.to_csv(VAR_DIR / f"manifest_{variant}.csv", index=False)
    print(f"\n[variants] {len(out)}/{len(man)} cells x {len(VARIANTS)} variants, "
          f"{n_missing} missing")


if __name__ == "__main__":
    main()
