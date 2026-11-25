"""
Calibrate the watershed cell-segmentation PARAMETERS against the manual
masks (use your annotations to improve the classical segmentation, without
training a deep model).

This grid-searches the tunable knobs of segment_cells
(threshold factor, closing radius, DIC texture/gradient weights) to maximise
agreement (mean IoU + detection F1) with the manual instance masks in
annotations/<cond>/<field>.png, then prints the best parameters to paste
into config.py and re-run the full pipeline.

Run (after annotations_to_labels):
    python -m pipeline.tune_watershed

Outputs (output/seg_eval/):
    watershed_tuning.csv     every parameter combo and its score
    watershed_tuning.txt     best params + before/after vs current defaults
"""
import glob
import os
import itertools
import warnings
import numpy as np
import pandas as pd
from PIL import Image

from . import config as C
from . import io_utils, segmentation
from .annotation_eval import load_instance_mask, evaluate_field

warnings.filterwarnings("ignore")
ANN = C.ROOT / "annotations"
OUT = C.OUTPUT / "seg_eval"

# search grid (kept modest so it runs on CPU in a few minutes)
GRID = dict(
    thresh_factor=[0.20, 0.30, 0.40, 0.55],
    close_radius=[5, 9, 13],
    tex_w=[0.6, 1.0],
    grad_w=[0.3, 0.6],
)


def _load_cases():
    cases = []
    for cond in C.CONDITIONS:
        for p in glob.glob(str(ANN / cond / "*.png")):
            field = os.path.splitext(os.path.basename(p))[0]
            ch = io_utils.load_field(field, str(C.ROOT / cond / field))
            if ch is None:
                continue
            gt = load_instance_mask(p)
            if gt.shape != ch["shape"]:
                gt = np.asarray(Image.fromarray(gt.astype(np.int32)).resize(
                    ch["shape"][::-1], Image.NEAREST))
            nuc = segmentation.segment_nuclei(ch["nuc"])   # precompute once
            cases.append((cond, field, ch, gt, nuc))
    return cases


def _score(cases, **params):
    f1s, ious = [], []
    for cond, field, ch, gt, nuc in cases:
        pred = segmentation.segment_cells(ch["dic"], ch["mito"], nuc, **params)
        m = evaluate_field(gt, pred)
        f1s.append(m["f1"])
        ious.append(m["mean_iou"] if not np.isnan(m["mean_iou"]) else 0.0)
    return float(np.mean(f1s)), float(np.mean(ious))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = _load_cases()
    if not cases:
        print("No manual masks found; run annotations_to_labels first."); return
    print(f"Tuning against {len(cases)} manual masks...")

    # baseline = current config defaults
    base_f1, base_iou = _score(cases)
    print(f"current defaults: F1={base_f1:.3f}  IoU={base_iou:.3f}")

    keys = list(GRID)
    rows = []
    combos = list(itertools.product(*[GRID[k] for k in keys]))
    for i, vals in enumerate(combos):
        params = dict(zip(keys, vals))
        f1, iou = _score(cases, **params)
        rows.append({**params, "f1": f1, "mean_iou": iou,
                     "score": 0.5 * f1 + 0.5 * iou})
        if (i + 1) % 6 == 0:
            print(f"  {i+1}/{len(combos)} combos tested")

    df = pd.DataFrame(rows).sort_values("score", ascending=False)
    df.to_csv(OUT / "watershed_tuning.csv", index=False)
    best = df.iloc[0]

    txt = [
        f"Watershed parameter tuning ({len(cases)} manual masks)",
        f"current defaults : F1={base_f1:.3f}  IoU={base_iou:.3f}",
        "",
        "BEST parameters:",
        f"  CELL_FG_THRESH_FACTOR = {best.thresh_factor}",
        f"  CELL_CLOSE_RADIUS     = {int(best.close_radius)}",
        f"  CELL_TEX_W            = {best.tex_w}",
        f"  CELL_GRAD_W           = {best.grad_w}",
        f"  -> F1={best.f1:.3f}  IoU={best.mean_iou:.3f}  "
        f"(was F1={base_f1:.3f} IoU={base_iou:.3f})",
        "",
        "Top 5 combos:",
        df.head(5).to_string(index=False),
        "",
        "If improved, paste BEST values into config.py and re-run the pipeline.",
    ]
    report = "\n".join(txt)
    (OUT / "watershed_tuning.txt").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
