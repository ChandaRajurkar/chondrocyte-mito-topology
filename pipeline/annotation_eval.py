"""
Validate automatic cell segmentation against manual instance masks.

Put manual instance label masks in annotations/<condition>/<field>.(png|tif)
(see annotations/README.md), then run:
    python -m pipeline.annotation_eval

Computes, per annotated field and overall:
  * detection precision/recall/F1 at IoU>=0.5 (matched cells)
  * mean IoU and Dice of matched cells
  * merge errors  (one auto cell covers >1 manual cell -> under-splits touching cells)
  * split errors  (one manual cell covered by >1 auto cell -> over-segments)
  * missed cells / spurious cells
Saves side-by-side overlays (manual=cyan, auto=green) for visual inspection.

Outputs (output/seg_eval/):
    seg_eval_report.txt
    seg_eval_per_field.csv
    overlay_<condition>_<field>.png
"""
import glob
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from skimage import measure
from skimage.segmentation import find_boundaries

from . import config as C
from . import io_utils, segmentation

warnings.filterwarnings("ignore")
ANN_DIR = C.ROOT / "annotations"
OUT = C.OUTPUT / "seg_eval"


def load_instance_mask(path):
    """Load a manual mask as an integer instance label image."""
    im = np.asarray(Image.open(path))
    if im.ndim == 3:                       # RGB colour labels -> map colours to ids
        flat = im.reshape(-1, im.shape[2])
        uniq, inv = np.unique(flat, axis=0, return_inverse=True)
        lab = inv.reshape(im.shape[:2])
        # send the most common colour (background) to 0
        bg = np.bincount(lab.ravel()).argmax()
        lab[lab == bg] = -1
        return measure.label(lab + 1, background=0)
    return measure.label(im, background=0)


def _iou_matrix(gt, pred):
    gt_ids = [i for i in np.unique(gt) if i != 0]
    pr_ids = [i for i in np.unique(pred) if i != 0]
    M = np.zeros((len(gt_ids), len(pr_ids)))
    for a, g in enumerate(gt_ids):
        gm = gt == g
        ga = gm.sum()
        for b, p in enumerate(pr_ids):
            pm = pred == p
            inter = np.logical_and(gm, pm).sum()
            if inter == 0:
                continue
            M[a, b] = inter / (ga + pm.sum() - inter)
    return M, gt_ids, pr_ids


def evaluate_field(gt, pred):
    M, gt_ids, pr_ids = _iou_matrix(gt, pred)
    n_gt, n_pr = len(gt_ids), len(pr_ids)
    if n_gt == 0 or n_pr == 0:
        return dict(n_manual=n_gt, n_auto=n_pr, tp=0, precision=0, recall=0,
                    f1=0, mean_iou=np.nan, mean_dice=np.nan, merges=0, splits=0)
    # greedy one-to-one matching at IoU>=0.5
    tp, ious = 0, []
    Mc = M.copy()
    while Mc.size and Mc.max() >= 0.5:
        i, j = np.unravel_index(Mc.argmax(), Mc.shape)
        ious.append(Mc[i, j]); tp += 1
        Mc[i, :] = 0; Mc[:, j] = 0
    precision = tp / n_pr
    recall = tp / n_gt
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
    mean_iou = float(np.mean(ious)) if ious else np.nan
    mean_dice = float(np.mean([2 * x / (1 + x) for x in ious])) if ious else np.nan
    # merges: an auto cell overlapping (>0.2 IoU) more than one manual cell
    merges = int(((M > 0.2).sum(axis=0) > 1).sum())
    splits = int(((M > 0.2).sum(axis=1) > 1).sum())
    return dict(n_manual=n_gt, n_auto=n_pr, tp=tp, precision=precision,
                recall=recall, f1=f1, mean_iou=mean_iou, mean_dice=mean_dice,
                merges=merges, splits=splits)


def overlay(field, cond, ch, gt, pred, path):
    h, w = ch["shape"]
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[..., 0] = np.clip(ch["mito"], 0, 255)
    rgb[..., 2] = np.clip(ch["nuc"], 0, 255)
    rgb[find_boundaries(gt, mode="outer")] = [0, 255, 255]    # manual = cyan
    rgb[find_boundaries(pred, mode="outer")] = [0, 255, 0]    # auto = green
    Image.fromarray(rgb).save(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    masks = []
    for cond in C.CONDITIONS:
        for p in glob.glob(str(ANN_DIR / cond / "*")):
            if p.lower().endswith((".png", ".tif", ".tiff")):
                masks.append((cond, p))
    if not masks:
        print(f"No annotation masks found under {ANN_DIR}/<condition>/.\n"
              f"See annotations/README.md for the expected layout.")
        return

    rows = []
    for cond, p in masks:
        field = os.path.splitext(os.path.basename(p))[0]
        fdir = C.ROOT / cond / field
        ch = io_utils.load_field(field, str(fdir))
        if ch is None:
            print(f"[skip] {cond}/{field}: cannot load field channels")
            continue
        gt = load_instance_mask(p)
        if gt.shape != ch["shape"]:
            gt = np.asarray(Image.fromarray(gt.astype(np.int32)).resize(
                ch["shape"][::-1], Image.NEAREST))
        pred = segmentation.segment_field(ch)["cell"]
        m = evaluate_field(gt, pred)
        m.update(condition=cond, field=field)
        rows.append(m)
        overlay(field, cond, ch, gt, pred,
                OUT / f"overlay_{cond}_{field}.png")
        print(f"{cond}/{field}: F1={m['f1']:.2f} meanIoU={m['mean_iou']:.2f} "
              f"merges={m['merges']} splits={m['splits']} "
              f"(manual {m['n_manual']} vs auto {m['n_auto']})")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "seg_eval_per_field.csv", index=False)
    agg = (f"Annotated fields: {len(df)}\n"
           f"Detection F1 @IoU>=0.5 : {df.f1.mean():.3f}\n"
           f"Mean IoU (matched)     : {df.mean_iou.mean():.3f}\n"
           f"Mean Dice (matched)    : {df.mean_dice.mean():.3f}\n"
           f"Precision / Recall     : {df.precision.mean():.3f} / {df.recall.mean():.3f}\n"
           f"Total merge errors     : {int(df.merges.sum())}  "
           f"(touching cells fused)\n"
           f"Total split errors     : {int(df.splits.sum())}  "
           f"(cells over-segmented)\n"
           f"Manual cells / Auto cells: {int(df.n_manual.sum())} / {int(df.n_auto.sum())}\n")
    (OUT / "seg_eval_report.txt").write_text(agg, encoding="utf-8")
    print("\n" + agg)
    print(f"Overlays + report in {OUT}")


if __name__ == "__main__":
    main()
