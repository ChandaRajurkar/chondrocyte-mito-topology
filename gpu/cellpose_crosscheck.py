"""
Cellpose cross-check: adjudicate merge-candidate cells vs true
multinucleation. GPU recommended (CPU works, slower).

Background: single_cell_qc flagged ~3-6% of canonical cells as possible
watershed merges (fused nucleus seed). But senescent cells can be GENUINELY
multinucleated, so flags must be adjudicated, not deleted. Rule (precedent:
CelloType's cross-method IoU agreement, Nat Methods 2024):

  For each canonical cell, run Cellpose on the UNMASKED 256 px crop and
  compare with the watershed footprint (the non-zero region of the paired
  hardmask crops_v2 crop -- same window, pixel-aligned; note it includes
  the 5 px mask dilation):
    - n_cp_split  : Cellpose cells having >=30% of their area inside the
                    watershed footprint. >=2  => watershed MERGED two cells.
    - n_cp_nuclei : Cellpose 'nuclei'-model nuclei whose centroid falls
                    inside the footprint. >=2 with n_cp_split==1
                    => candidate TRUE multinucleated cell (biology).
    - iou         : footprint IoU with the single best-matching Cellpose
                    cell (agreement quality).

Verdicts: 'merge_split_by_cellpose' | 'multinucleated_candidate' |
          'single' | 'no_cellpose_cell'

Outputs: outputs/cellpose_crosscheck.csv + printed per-condition summary.

Run:  python cellpose_crosscheck.py              # all 1054 cells
      python cellpose_crosscheck.py --flagged-only
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PKG = Path(__file__).resolve().parent
REPO_ROOT = PKG.parent
DATA = Path(os.environ.get("CHONDRO_DATA_DIR", REPO_ROOT / "data"))
OUT = Path(os.environ.get("CHONDRO_GPU_OUT", REPO_ROOT / "results" / "gpu"))
MANIFEST = DATA / "canonical_manifest_v2.csv"
QC = DATA / "canonical_qc.csv"
HARD_DIR = DATA / "crops_v2"
UNMASKED_DIR = DATA / "crop_variants" / "unmasked"
SPLIT_AREA_FRAC = 0.30


def load_models():
    from cellpose import models
    try:
        cyto = models.CellposeModel(gpu=True, model_type="cyto3")
        nuc = models.CellposeModel(gpu=True, model_type="nuclei")
    except TypeError:  # cellpose 4.x dropped model_type for some classes
        cyto = models.CellposeModel(gpu=True)
        nuc = cyto
    return cyto, nuc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flagged-only", action="store_true",
                    help="only cells flagged by single-cell QC")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    man = pd.read_csv(MANIFEST)
    qc = pd.read_csv(QC)
    df = man.merge(qc[["condition", "field", "cell_id", "flag_fused_nucleus",
                       "flag_low_solidity", "qc_single"]],
                   on=["condition", "field", "cell_id"], how="left")
    if args.flagged_only:
        df = df[~df["qc_single"].fillna(True)].reset_index(drop=True)
    print(f"{len(df)} cells to cross-check")

    cyto, nuc = load_models()
    rows = []
    for start in range(0, len(df), args.batch):
        chunk = df.iloc[start:start + args.batch]
        imgs, fps = [], []
        for _, r in chunk.iterrows():
            a = np.asarray(Image.open(UNMASKED_DIR / r["crop_path"]))
            h = np.asarray(Image.open(HARD_DIR / r["crop_path"]))
            imgs.append(a)
            fps.append(h.any(axis=2))
        # crops: R=mito, G=nucleus, B=DIC -> cyto from DIC, nucleus from G
        cp_cells = cyto.eval(imgs, diameter=None, channels=[3, 2])[0]
        cp_nucs = nuc.eval([im[..., 1] for im in imgs], diameter=None,
                           channels=[0, 0])[0]
        for (_, r), cells, nucs, fp in zip(chunk.iterrows(), cp_cells,
                                           cp_nucs, fps):
            n_split, best_iou = 0, 0.0
            for lb in np.unique(cells)[1:]:
                m = cells == lb
                if m.sum() == 0:
                    continue
                inside = (m & fp).sum() / m.sum()
                if inside >= SPLIT_AREA_FRAC:
                    n_split += 1
                iou = (m & fp).sum() / max((m | fp).sum(), 1)
                best_iou = max(best_iou, iou)
            n_nuclei = 0
            for lb in np.unique(nucs)[1:]:
                ys, xs = np.nonzero(nucs == lb)
                if len(ys) and fp[int(ys.mean()), int(xs.mean())]:
                    n_nuclei += 1
            if n_split == 0:
                verdict = "no_cellpose_cell"
            elif n_split >= 2:
                verdict = "merge_split_by_cellpose"
            elif n_nuclei >= 2:
                verdict = "multinucleated_candidate"
            else:
                verdict = "single"
            rows.append({"condition": r["condition"], "field": r["field"],
                         "cell_id": r["cell_id"],
                         "flag_fused_nucleus": r["flag_fused_nucleus"],
                         "n_cp_split": n_split, "n_cp_nuclei": n_nuclei,
                         "best_iou": round(best_iou, 3), "verdict": verdict})
        print(f"  {min(start + args.batch, len(df))}/{len(df)}", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "cellpose_crosscheck.csv", index=False)
    print(f"\nsaved -> {OUT / 'cellpose_crosscheck.csv'}\n")
    print(res.groupby(["condition", "verdict"]).size().unstack(fill_value=0)
          .to_string())
    print("\nmedian IoU (watershed vs best Cellpose cell):",
          round(res["best_iou"].median(), 3))
    flagged = res[res["flag_fused_nucleus"] == True]  # noqa: E712
    if len(flagged):
        print("\nAdjudication of fused-nucleus flags:")
        print(flagged["verdict"].value_counts().to_string())


if __name__ == "__main__":
    main()
