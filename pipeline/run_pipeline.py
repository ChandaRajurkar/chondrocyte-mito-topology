"""
Main pipeline: segment every field, extract per-cell features, save
masks, QC overlays, and CSV tables.

Run:
    python -m pipeline.run_pipeline            # all conditions
    python -m pipeline.run_pipeline --limit 3  # quick smoke test (3 fields/cond)

Outputs (under output/):
    masks/<cond>/<field>/{nucleus,mito,cell}_mask.png
    qc_overlays/<cond>/<field>.png
    features/single_cell_features.csv
    features/per_image_summary.csv
    features/skipped_fields.csv
"""
import argparse
import warnings
import numpy as np
import pandas as pd
from PIL import Image
from skimage import measure, color
from tqdm import tqdm

from . import config as C
from . import io_utils, segmentation, features
from .graph_features import mito_graph_features
from .spatial_features import spatial_features

warnings.filterwarnings("ignore")


def _save_png(arr, path, dpi=(300, 300)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path, dpi=dpi)


def _label_to_rgb(labels):
    return (color.label2rgb(labels, bg_label=0) * 255).astype(np.uint8)


def _qc_overlay(ch, seg):
    """Composite RGB: cell boundary (magenta) + mito boundary (green) + nucleus boundary (yellow)."""
    h, w = ch["shape"]
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[..., 0] = np.clip(ch["mito"], 0, 255)
    rgb[..., 2] = np.clip(ch["nuc"], 0, 255)
    from skimage.segmentation import find_boundaries
    cb = find_boundaries(seg["cell"], mode="outer")
    nb = find_boundaries(seg["nuc"], mode="outer")
    mb = find_boundaries(seg["mito"], mode="outer")
    rgb[mb] = [0, 255, 0]      # Mito boundary: Green
    rgb[nb] = [255, 255, 0]    # Nucleus boundary: Yellow
    rgb[cb] = [255, 0, 255]    # Cell boundary: Magenta
    return rgb


def process_field(condition, field_name, field_dir, save_masks=True,
                  method=None, suffix=""):
    ch = io_utils.load_field(field_name, field_dir)
    if ch is None:
        return None, {"condition": condition, "field": field_name,
                      "reason": "missing mito/nucleus channel"}

    seg = segmentation.segment_field(ch, method=method)
    nuc_u8 = ch["nuc"].astype(np.uint8)
    dic_u8 = ch["dic"].astype(np.uint8)
    mito_mask = seg["mito"]

    nuc_regions = {r.label: r for r in
                   measure.regionprops(seg["nuc"], intensity_image=ch["nuc"])}
    cell_regions = {r.label: r for r in measure.regionprops(seg["cell"])}
    contacts = segmentation.contact_flags(seg["cell"])

    rows = []
    for cid, creg in cell_regions.items():
        if cid not in nuc_regions:        # require a matched nucleus
            continue
        nreg = nuc_regions[cid]
        cell_mask = seg["cell"] == cid
        nuc_mask = seg["nuc"] == cid

        row = {"condition": condition,
               "group": C.CONDITION_GROUP[condition],
               "field": field_name,
               "cell_id": cid}
        row.update(features.nucleus_features(nreg, nuc_u8))
        row.update(features.nucleus_texture(nuc_u8, nuc_mask))
        row.update(features.cell_features(creg))
        row.update(features.cell_texture(dic_u8, cell_mask))
        row.update(features.mito_features(cell_mask, ch["mito"], mito_mask))
        # graph-theoretic mitochondrial network features
        row.update(mito_graph_features(cell_mask, mito_mask, ch["mito"]))
        # spatial mito-nucleus relationship features
        row.update(spatial_features(cell_mask, nuc_mask, mito_mask, ch["mito"]))
        # nucleus : cytoplasm ratio
        row["nuc_cyto_ratio"] = (row["nuc_area"] / row["cell_area"]
                                 if row["cell_area"] else np.nan)
        # overlap / edge handling flags
        n_neigh, touch_neigh, touch_edge = contacts.get(cid, (0, False, False))
        row["n_neighbors"] = n_neigh
        row["touches_neighbor"] = touch_neigh
        row["touches_image_edge"] = touch_edge
        rows.append(row)

    if save_masks:
        md = (C.OUTPUT / f"masks{suffix}") / condition / field_name
        _save_png(_label_to_rgb(seg["nuc"]), md / "nucleus_mask.png")
        _save_png((mito_mask * 255).astype(np.uint8), md / "mito_mask.png")
        _save_png(_label_to_rgb(seg["cell"]), md / "cell_mask.png")
        _save_png(_qc_overlay(ch, seg),
                  (C.OUTPUT / f"qc_overlays{suffix}") / condition / f"{field_name}.png")

    return rows, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="process only N fields per condition (smoke test)")
    ap.add_argument("--no-masks", action="store_true", help="skip mask/overlay PNGs")
    ap.add_argument("--method", choices=["watershed", "cellpose"], default="watershed",
                    help="cell-segmentation backend")
    args = ap.parse_args()

    # method-specific output suffix so watershed & cellpose runs coexist
    suffix = "" if args.method == "watershed" else f"_{args.method}"
    C.FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    all_rows, skipped = [], []
    print(f"Segmentation method: {args.method}")

    for cond in C.CONDITIONS:
        fields = list(io_utils.list_fields(cond))
        if args.limit:
            fields = fields[:args.limit]
        for fname, fdir in tqdm(fields, desc=cond):
            rows, skip = process_field(cond, fname, fdir, save_masks=not args.no_masks,
                                       method=args.method, suffix=suffix)
            if skip:
                skipped.append(skip)
            elif rows:
                all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    out_csv = C.FEATURE_DIR / f"single_cell_features{suffix}.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n[saved] {out_csv}  ({len(df)} cells, {df.shape[1]} columns)")

    if len(df):
        num = df.select_dtypes("number").columns
        summary = (df.groupby(["condition", "group", "field"])[num]
                     .mean().reset_index())
        summary["n_cells"] = (df.groupby(["condition", "group", "field"])
                                .size().values)
        spath = C.FEATURE_DIR / f"per_image_summary{suffix}.csv"
        summary.to_csv(spath, index=False)
        print(f"[saved] {spath}  ({len(summary)} fields)")

    if skipped:
        spath = C.FEATURE_DIR / "skipped_fields.csv"
        pd.DataFrame(skipped).to_csv(spath, index=False)
        print(f"[saved] {spath}  ({len(skipped)} skipped)")

    if len(df):
        print("\nCells per condition:")
        print(df.groupby("condition").size().to_string())


if __name__ == "__main__":
    main()
