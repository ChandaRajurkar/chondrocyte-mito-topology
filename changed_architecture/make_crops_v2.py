"""
Crop protocol v2 — masked 256x256 native-resolution single-cell crops.

Fixes the two defects identified in the v1 crop audit:
  1. the 128 px window is smaller than the median cell (median capture 38%),
     so the window widens to 256 px (covers the 95th-percentile cell);
  2. no mask was ever applied, so 65% of crops contained neighbouring cells
     and crowding is condition-dependent (TNF-a 3.46 cells/crop vs bgal 1.17)
     -- a confluence confound. v2 hard-zeroes every pixel outside the target
     cell's mask (dilated by CROP_V2_MASK_DILATE_PX to keep membrane context).

Crops are saved at NATIVE 256 px (no stored downsampling): the old chain
stored 128->64 and then upsampled 64->224 for ViT, destroying the small
fragmented mitochondria that define the senescent phenotype (median bgal
object ~4 px after downsampling). Each model now resizes at load time.

The split is NOT regenerated. Rows come from the frozen
data/canonical_manifest.csv (condition, field,
cell_id, fold); segmentation is re-run with the same deterministic
watershed code, and each canonical cell_id is looked up in the label
image. Cells whose label no longer exists are reported, never guessed.

Outputs:
  data/crops_v2/<cond>/<field>_cell<cid>.png
  data/canonical_manifest_v2.csv
      same rows + crop_path + audit columns:
      captured_frac   fraction of the target-cell mask inside the window
      other_cell_frac fraction of window pixels belonging to OTHER cells
                      before masking (0 after masking, kept for the audit)

Run on the machine holding the raw images:
    python -m changed_architecture.make_crops_v2                # all fields
    python -m changed_architecture.make_crops_v2 --limit-fields 2   # smoke test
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

warnings.filterwarnings("ignore")   # skimage 0.26 deprecation chatter

WINDOW = C.CROP_V2_WINDOW
DILATE = C.CROP_V2_MASK_DILATE_PX

V2_DIR = C.DATA_DIR / "crops_v2"
V2_MANIFEST = C.DATA_DIR / "canonical_manifest_v2.csv"
V1_MANIFEST = C.DATA_DIR / "canonical_manifest.csv"


def crop_window(img, cy, cx, h, w):
    """256 px window centred on (cy, cx), zero-padded at image borders."""
    half = WINDOW // 2
    y0, y1, x0, x1 = cy - half, cy + half, cx - half, cx + half
    out = np.zeros((WINDOW, WINDOW), img.dtype)
    yy0, yy1 = max(0, y0), min(h, y1)
    xx0, xx1 = max(0, x0), min(w, x1)
    out[yy0 - y0:yy0 - y0 + (yy1 - yy0),
        xx0 - x0:xx0 - x0 + (xx1 - xx0)] = img[yy0:yy1, xx0:xx1]
    return out


def process_field(cond, fname, fdir, wanted, selem):
    """Masked v2 crops for the canonical cells of one field."""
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
        target = cell_win == cid
        mask = binary_dilation(target, selem)

        n_target_total = int((cells == cid).sum())
        captured = float(target.sum() / n_target_total) if n_target_total else 0.0
        other = float(((cell_win != cid) & (cell_win > 0)).mean())

        stack = []
        for key in C.CROP_CHANNEL_ORDER:
            sub = crop_window(ch[key], cy, cx, h, w)
            sub = np.clip(sub, 0, 255).astype(np.uint8)
            sub[~mask] = 0                       # the actual v2 fix
            stack.append(sub)
        rgb = np.dstack(stack)

        rel = f"{cond}/{fname}_cell{cid}.png"
        out = V2_DIR / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(out)
        rows.append({"condition": cond, "field": fname, "cell_id": cid,
                     "crop_path": rel, "captured_frac": round(captured, 4),
                     "other_cell_frac": round(other, 4)})
    return rows, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-fields", type=int, default=None,
                    help="process only the first N fields per condition (smoke test)")
    args = ap.parse_args()

    man = pd.read_csv(V1_MANIFEST)
    selem = disk(DILATE)
    field_dirs = {cond: dict(io_utils.list_fields(cond)) for cond in C.CONDITIONS}

    all_rows, all_missing = [], []
    t0 = time.time()
    for cond in C.CONDITIONS:
        sub = man[man.condition == cond]
        fields = list(sub["field"].unique())
        if args.limit_fields:
            fields = fields[:args.limit_fields]
        for fname in fields:
            fdir = field_dirs[cond].get(fname)
            if fdir is None:
                all_missing.extend((cond, fname, cid) for cid in
                                   sub[sub.field == fname]["cell_id"])
                continue
            wanted = sub[sub.field == fname]["cell_id"].tolist()
            rows, missing = process_field(cond, fname, fdir, wanted, selem)
            all_rows.extend(rows)
            all_missing.extend((cond, fname, cid) for cid in missing)
        print(f"  {cond}: {sum(r['condition'] == cond for r in all_rows)} crops "
              f"({time.time() - t0:.0f}s)")

    v2 = pd.DataFrame(all_rows)
    out = man.drop(columns=["crop_path"]).merge(
        v2, on=["condition", "field", "cell_id"], how="inner", validate="1:1")

    # governance: fold assignment must be byte-identical to v1
    chk = man.merge(out[["condition", "field", "cell_id", "fold"]],
                    on=["condition", "field", "cell_id"], suffixes=("_v1", "_v2"))
    assert (chk["fold_v1"] == chk["fold_v2"]).all(), "fold assignment changed!"

    out.to_csv(V2_MANIFEST, index=False)
    print(f"\n[v2] {len(out)}/{len(man)} canonical cells re-cropped -> {V2_MANIFEST}")
    print(f"[v2] median captured_frac {out.captured_frac.median():.3f} "
          f"(v1 audit: 0.379); mean other_cell_frac before masking "
          f"{out.other_cell_frac.mean():.3f} (now zeroed)")
    if all_missing:
        miss = pd.DataFrame(all_missing, columns=["condition", "field", "cell_id"])
        miss.to_csv(V2_DIR.parent / "crops_v2_missing.csv", index=False)
        print(f"[v2] WARNING: {len(miss)} canonical cells not found on "
              f"re-segmentation -> crops_v2_missing.csv. Investigate before "
              f"training; do NOT silently drop them.")


if __name__ == "__main__":
    main()
