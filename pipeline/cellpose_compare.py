"""
Side-by-side comparison: OUR segmentation vs CELLPOSE (and vs manual masks
if available).

Requires Cellpose installed and its model weights (needs internet the first
time to download the model):
    python -m pip install cellpose
    python -m pipeline.cellpose_compare                 # the 10 annotated fields
    python -m pipeline.cellpose_compare --all            # every field (slow)
    python -m pipeline.cellpose_compare --diameter 120   # tune expected cell size

What it does:
  * runs Cellpose (cyto3) on DIC (+ nucleus as a 2nd channel),
  * runs our deterministic segmentation,
  * saves a side-by-side overlay per field (ours=green, cellpose=magenta),
  * if manual FILLED instance masks exist in annotations/<cond>/<field>.png,
    reports detection F1 / mean-IoU for BOTH methods vs the manual ground truth.

Outputs (output/cellpose_compare/):
    compare_<cond>_<field>.png
    cellpose_vs_ours.csv   (only when manual masks are present)
"""
import argparse
import glob
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from skimage.segmentation import find_boundaries

from . import config as C
from . import io_utils, segmentation

warnings.filterwarnings("ignore")
OUT = C.OUTPUT / "cellpose_compare"
ANN = C.ROOT / "annotations"


def _annotated_fields():
    out = []
    for f in glob.glob(str(ANN / "*.jpg")):
        field = os.path.basename(f).replace("_c2.jpg", "").replace(".jpg", "")
        for cond in C.CONDITIONS:
            if (C.ROOT / cond / field).is_dir():
                out.append((cond, field)); break
    return out


def _all_fields():
    out = []
    for cond in C.CONDITIONS:
        for field, _ in io_utils.list_fields(cond):
            out.append((cond, field))
    return out


def run_cellpose(model, ch):
    """
    Run Cellpose on a 3-channel image (DIC, nucleus, empty).
    Handles both v4 Cellpose-SAM (no `channels` arg) and v<4 (cyto, needs
    `channels=[1,2]`).
    """
    rgb = np.stack([ch["dic"], ch["nuc"], np.zeros_like(ch["dic"])], -1).astype(np.float32)
    diam = getattr(model, "_diam", None)
    for kwargs in ({"channels": [1, 2], "diameter": diam},
                   {"channels": [1, 2]},
                   {"diameter": diam},
                   {}):
        try:
            out = model.eval(rgb, **{k: v for k, v in kwargs.items() if v is not None})
            return np.asarray(out[0]).astype(np.int32)
        except TypeError:
            continue
    raise RuntimeError("Could not call Cellpose model.eval with any known signature")


def _overlay(ax, ch, labels, title, color):
    h, w = ch["shape"]
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[..., 0] = np.clip(ch["mito"], 0, 255)
    rgb[..., 2] = np.clip(ch["nuc"], 0, 255)
    rgb[find_boundaries(labels, mode="outer")] = color
    ax.imshow(rgb); ax.set_title(title, fontsize=10); ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--diameter", type=float, default=None)
    args = ap.parse_args()

    try:
        from cellpose import models
    except Exception:
        print("Cellpose not installed. Run:  python -m pip install cellpose\n"
              "(first run also needs internet to download the cyto3 weights).")
        return

    OUT.mkdir(parents=True, exist_ok=True)
    model = None
    for kw in ({}, {"model_type": "cyto3"}):    # v4 takes no model_type; v<4 does
        try:
            model = models.CellposeModel(gpu=False, **kw)
            break
        except Exception:
            continue
    if model is None:
        print("Could not load any Cellpose model (needs internet on first use).")
        return
    model._diam = args.diameter

    fields = _all_fields() if args.all else _annotated_fields()
    if not fields:
        print("No fields to compare."); return

    have_manual = (ANN / fields[0][0] / f"{fields[0][1]}.png").exists()
    rows = []
    for cond, field in fields:
        ch = io_utils.load_field(field, str(C.ROOT / cond / field))
        if ch is None:
            continue
        ours = segmentation.segment_field(ch)["cell"]
        cp = run_cellpose(model, ch)

        fig, ax = plt.subplots(1, 2, figsize=(11, 5.5))
        _overlay(ax[0], ch, ours, "OURS (watershed)", [0, 255, 0])
        _overlay(ax[1], ch, cp, "CELLPOSE cyto3", [255, 0, 255])
        fig.suptitle(f"{cond}/{field}", fontsize=11)
        fig.tight_layout()
        fig.savefig(OUT / f"compare_{cond}_{field}.png", dpi=130)
        plt.close(fig)

        mpath = ANN / cond / f"{field}.png"
        if mpath.exists():
            from .annotation_eval import load_instance_mask, evaluate_field
            gt = load_instance_mask(mpath)
            mo = evaluate_field(gt, ours)
            mc = evaluate_field(gt, cp)
            rows.append(dict(condition=cond, field=field,
                             ours_F1=mo["f1"], ours_IoU=mo["mean_iou"],
                             cellpose_F1=mc["f1"], cellpose_IoU=mc["mean_iou"]))
        print(f"{cond}/{field}: ours {ours.max()} cells | cellpose {cp.max()} cells")

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(OUT / "cellpose_vs_ours.csv", index=False)
        print("\n", df.round(3).to_string(index=False))
        print(f"\nMean: ours F1={df.ours_F1.mean():.3f} IoU={df.ours_IoU.mean():.3f} | "
              f"cellpose F1={df.cellpose_F1.mean():.3f} IoU={df.cellpose_IoU.mean():.3f}")
    print(f"\nOverlays in {OUT}")


if __name__ == "__main__":
    main()
