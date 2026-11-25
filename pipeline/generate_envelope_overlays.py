#!/usr/bin/env python3
"""
Generate 3-zone / envelope segmentation overlays stored in a separate directory:
  output/qc_overlays_envelope/<condition>/<field_name>.png

Visual scheme:
  - Background: Multi-channel confocal composite (DIC + PK Mito Red + Hoechst)
  - Mitochondria: Raw red signal in the cytoplasm outside the nucleus,
                  enclosed by a single continuous smooth Green outer loop per cell.
  - Nucleus: Enclosed by a Yellow boundary loop (blue/cyan Hoechst inside, zero green markings).
  - Cell: Outer boundary in Magenta loop (enclosing cell cytoplasm/lamellipodia on DIC).
Saved at 300 DPI.
"""
import sys, os, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
warnings.filterwarnings("ignore")

import numpy as np
from pathlib import Path
from PIL import Image
from skimage import morphology, segmentation, filters
from scipy import ndimage as ndi
from tqdm import tqdm

from pipeline import config as C, io_utils, segmentation as seg_mod

OUT_DIR = C.OUTPUT / "qc_overlays_envelope"

def create_envelope_overlay(fname, fdir, dpi=(600, 600)):
    ch = io_utils.load_field(fname, fdir)
    if ch is None:
        return None
    
    seg = seg_mod.segment_field(ch)
    
    # 1. Base composite image (DIC + Mito Red + Hoechst Blue)
    c13_files = list(Path(fdir).glob("*_c1-3.tif"))
    if c13_files:
        bg = np.array(Image.open(c13_files[0]).convert("RGB"))
    else:
        dic = np.clip(ch["dic"], 0, 255).astype(np.uint8)
        bg = np.stack([dic, dic, dic], axis=-1)
        bg[..., 0] = np.maximum(bg[..., 0], np.clip(ch["mito"], 0, 255).astype(np.uint8))
        bg[..., 2] = np.maximum(bg[..., 2], np.clip(ch["nuc"], 0, 255).astype(np.uint8))
        
    h, w = ch["shape"]
    mito_envelope = np.zeros((h, w), dtype=bool)
    
    # 2. Compute smooth, continuous outer envelope around the mitochondrial domain per cell
    for cid in np.unique(seg["cell"]):
        if cid == 0:
            continue
        cell_m = seg["cell"] == cid
        nuc_m = seg["nuc"] == cid
        
        # Mito belonging to this cell strictly outside the nucleus
        cell_mito = (seg["mito"] > 0) & cell_m & (~nuc_m)
        if cell_mito.sum() < 20:
            continue
        
        # Morphological closing of mito + nucleus to bridge reticular network
        closed = morphology.binary_closing(cell_mito | nuc_m, morphology.disk(13))
        closed = ndi.binary_fill_holes(closed)
        
        # Gaussian smoothing to obtain a plain single outer contour loop
        smooth = filters.gaussian(closed.astype(float), sigma=2.5, truncate=2.0) > 0.4
        smooth = ndi.binary_fill_holes(smooth) & cell_m
        mito_envelope |= smooth
        
    # 3. Outer boundary loops
    mb_outer = segmentation.find_boundaries(mito_envelope, mode="outer")
    # Strictly remove any green line inside or overlapping the nucleus
    mb_outer = mb_outer & (~(seg["nuc"] > 0))
    
    nb_outer = segmentation.find_boundaries(seg["nuc"], mode="outer")
    cb_outer = segmentation.find_boundaries(seg["cell"], mode="outer")
    
    # Crisp 2px wide lines for high visibility at 600 DPI
    mb_draw = morphology.binary_dilation(mb_outer, morphology.disk(1)) & (~(seg["nuc"] > 0))
    nb_draw = morphology.binary_dilation(nb_outer, morphology.disk(1))
    cb_draw = morphology.binary_dilation(cb_outer, morphology.disk(1))
    
    overlay = bg.copy()
    
    # 4. Layering: Green mito loop -> Yellow nucleus loop -> Magenta cell loop
    overlay[mb_draw] = [0, 255, 0]      # Green mito envelope loop
    overlay[nb_draw] = [255, 255, 0]    # Yellow nucleus loop
    overlay[cb_draw] = [255, 0, 255]    # Magenta whole-cell boundary loop
    
    return overlay

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    t0 = time.time()
    
    print(f"Starting envelope overlay generation into separate folder: {OUT_DIR}")
    for cond in C.CONDITIONS:
        cond_dir = OUT_DIR / cond
        cond_dir.mkdir(parents=True, exist_ok=True)
        fields = list(io_utils.list_fields(cond))
        print(f"\nProcessing {cond} ({len(fields)} fields)...")
        
        for fname, fdir in tqdm(fields, desc=cond):
            overlay = create_envelope_overlay(fname, fdir)
            if overlay is not None:
                out_path = cond_dir / f"{fname}.png"
                im = Image.fromarray(overlay)
                im.save(out_path, dpi=(600, 600))
                total += 1
                
    elapsed = time.time() - t0
    print(f"\n✓ Successfully generated {total} envelope overlays in {OUT_DIR} ({elapsed:.1f}s, 600 DPI).")

if __name__ == "__main__":
    main()
