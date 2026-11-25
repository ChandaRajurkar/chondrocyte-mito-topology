#!/usr/bin/env python3
"""
Regenerate all QC overlays across all 5 conditions with updated color scheme:
  - Cell boundary: Magenta [255, 0, 255]
  - Mitochondria boundary: Green [0, 255, 0]
  - Nucleus boundary: Yellow [255, 255, 0]
All saved at 300 DPI.
"""
import sys, os, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
warnings.filterwarnings("ignore")

import numpy as np
from PIL import Image
from skimage import io, segmentation
from tqdm import tqdm

from pipeline import config as C, io_utils, segmentation as segmentation_module

def process_all_qc_overlays(dpi=(300, 300)):
    total_saved = 0
    start_time = time.time()
    
    for cond in C.CONDITIONS:
        fields = list(io_utils.list_fields(cond))
        print(f"\nProcessing {cond} ({len(fields)} fields)...")
        cond_out_dir = C.OUTPUT / "qc_overlays" / cond
        cond_out_dir.mkdir(parents=True, exist_ok=True)
        
        for fname, fdir in tqdm(fields, desc=cond):
            ch = io_utils.load_field(fname, fdir)
            if ch is None:
                continue
            
            # Compute fresh, exact segmentation directly (prevents label2rgb channel-0 slicing loss)
            seg = segmentation_module.segment_field(ch)
            
            cb = segmentation.find_boundaries(seg["cell"], mode="outer")
            nb = segmentation.find_boundaries(seg["nuc"], mode="outer")
            mb = segmentation.find_boundaries(seg["mito"], mode="outer")
            
            h, w = ch["shape"]
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
            rgb[..., 0] = np.clip(ch["mito"], 0, 255)  # raw PK Mito Red in Red channel
            rgb[..., 2] = np.clip(ch["nuc"], 0, 255)   # raw Hoechst in Blue channel
            
            # Overlay boundaries with user-specified color combination:
            # Draw mito boundary first, then nucleus boundary, then cell boundary on top
            rgb[mb] = [0, 255, 0]      # Mito boundary: Green
            rgb[nb] = [255, 255, 0]    # Nucleus boundary: Yellow
            rgb[cb] = [255, 0, 255]    # Cell boundary: Magenta
            
            out_file = cond_out_dir / f"{fname}.png"
            im = Image.fromarray(rgb)
            im.save(out_file, dpi=dpi)
            total_saved += 1
            
    elapsed = time.time() - start_time
    print(f"\n✓ Successfully regenerated {total_saved} QC overlays with true cell boundaries at {dpi[0]} DPI in {elapsed:.1f}s.")

if __name__ == "__main__":
    process_all_qc_overlays()
