"""
Detect candidate MULTINUCLEATED cells.

The primary (nucleus-seeded) pipeline cannot reveal multinucleation (it
splits one cell per nucleus). Here we instead segment whole cells with
Cellpose (independent of nuclei) and count how many nuclei fall inside
each cell. Cells with >=2 nuclei are multinucleation candidates.

Run:
    python -m pipeline.multinucleation                 # DMSO, H2o2, bgal
    python -m pipeline.multinucleation --all

CAVEAT (2D limitation): a Cellpose cell containing 2 nuclei may be a true
binucleate cell OR two overlapping/touching cells imaged in one plane.
Without a membrane marker or z-stack these cannot be fully distinguished,
so these are CANDIDATES, reported as an enrichment comparison vs control.

Outputs (output/multinucleation/):
    multinucleation_report.txt        per-condition % multinucleated
    multinucleation_counts.csv        nuclei-per-cell for every cell
    example_<cond>_<field>.png        overlays of multinucleated candidates
"""
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import measure
from skimage.segmentation import find_boundaries

from . import config as C
from . import io_utils, segmentation

warnings.filterwarnings("ignore")
OUT = C.OUTPUT / "multinucleation"


def nuclei_per_cell(cell_labels, nuc_labels):
    """For each cell, count distinct nuclei whose CENTROID lies inside it."""
    counts = {}
    for r in measure.regionprops(nuc_labels):
        cy, cx = map(int, r.centroid)
        cid = cell_labels[cy, cx]
        if cid != 0:
            counts[cid] = counts.get(cid, 0) + 1
    # cells with 0 nuclei aren't counted (no nucleus -> not a cell here)
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--max-examples", type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    conds = C.CONDITIONS if args.all else ["DMSO", "H2o2", "bgal"]
    model = segmentation._get_cellpose()
    rows, examples = [], {c: 0 for c in conds}

    for cond in conds:
        for fname, fdir in io_utils.list_fields(cond):
            ch = io_utils.load_field(fname, fdir)
            if ch is None:
                continue
            nuc = segmentation.segment_nuclei(ch["nuc"])
            # raw cellpose cells (NOT relabelled to nuclei) so multi-nucleus is visible
            rgb = np.stack([ch["dic"], ch["nuc"], np.zeros_like(ch["dic"])], -1).astype(np.float32)
            cells = None
            for kw in ({"diameter": C.CELLPOSE_DIAMETER}, {}):
                try:
                    cells = np.asarray(model.eval(rgb, **kw)[0]).astype(np.int32); break
                except TypeError:
                    continue
            if cells is None:
                continue
            counts = nuclei_per_cell(cells, nuc)
            for cid, n in counts.items():
                rows.append({"condition": cond, "field": fname,
                             "cell_id": cid, "n_nuclei": n})
            # save an example overlay if this field has a multinucleated candidate
            multi = [cid for cid, n in counts.items() if n >= 2]
            if multi and examples[cond] < args.max_examples:
                _save_example(ch, cells, nuc, multi, OUT / f"example_{cond}_{fname}.png")
                examples[cond] += 1
        print(f"  {cond}: scanned")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "multinucleation_counts.csv", index=False)

    lines = ["Multinucleation candidates (Cellpose cells with >=2 nuclei inside)", ""]
    for cond in conds:
        sub = df[df.condition == cond]
        if len(sub) == 0:
            lines.append(f"{cond}: no cells"); continue
        multi = (sub.n_nuclei >= 2).sum()
        pct = 100 * multi / len(sub)
        mx = int(sub.n_nuclei.max())
        lines.append(f"{cond:5s}: {len(sub):4d} cells | multinucleated(>=2) "
                     f"{multi:3d} ({pct:4.1f}%) | mean nuclei/cell "
                     f"{sub.n_nuclei.mean():.2f} | max {mx}")
    lines += ["",
              "CAVEAT: 2D imaging cannot fully separate a true binucleate cell",
              "from two overlapping cells; these are candidates. Compare the %",
              "in H2o2/bgal vs DMSO control for enrichment."]
    report = "\n".join(lines)
    (OUT / "multinucleation_report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"\nOutputs in {OUT}")


def _save_example(ch, cells, nuc, multi_ids, path):
    h, w = ch["shape"]
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[..., 0] = np.clip(ch["mito"], 0, 255)
    rgb[..., 2] = np.clip(ch["nuc"], 0, 255)
    # outline only the multinucleated candidate cells in green
    multi_mask = np.isin(cells, multi_ids)
    rgb[find_boundaries(multi_mask, mode="outer")] = [0, 255, 0]
    rgb[find_boundaries(nuc, mode="outer")] = [255, 255, 0]
    from PIL import Image
    Image.fromarray(rgb).save(path)


if __name__ == "__main__":
    main()
