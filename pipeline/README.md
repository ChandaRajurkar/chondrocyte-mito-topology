# Chondrocyte mitochondria / nucleus / morphology pipeline

Single-cell image-analysis pipeline for the `20260513_980_Extraction`
dataset: 5 conditions (DMSO, IL13, TNFa, H2o2, bgal), ~50 microscope
fields each, 4 exported TIFFs per field.

## Channel mapping (auto-detected, verified across all conditions)
| file | channel | stain |
|------|---------|-------|
| `*_c1.tif`   | mitochondria | PK Mito Red (red) |
| `*_c2.tif`   | DIC brightfield | grayscale |
| `*_c3.tif`   | nucleus | Hoechst (blue) |
| `*_c1-3.tif` | overlay composite | (not measured) |

## How to run
```bash
python -m pipeline.run_pipeline            # segment + extract features (all fields)
python -m pipeline.run_pipeline --limit 3  # quick smoke test
python -m pipeline.analyze                 # stats, embeddings, classifier
```

## Outputs (`output/`)
```
masks/<cond>/<field>/nucleus_mask.png   coloured nucleus labels
                     mito_mask.png       binary mitochondria
                     cell_mask.png       coloured whole-cell labels
qc_overlays/<cond>/<field>.png          mito+nucleus+boundaries (visual QC)
features/single_cell_features.csv       ONE ROW PER CELL (the main table)
features/per_image_summary.csv          field-level means
features/skipped_fields.csv             fields missing channels
analysis/                               stats, PCA/UMAP, classifier, importances
```

## Segmentation (our own, no Cellpose)
Deterministic classical pipeline — chosen because there are no
ground-truth masks and n=1, so a learned segmenter cannot be validated:
- **Nucleus**: Hoechst → Gaussian → Otsu → distance-transform watershed (splits touching nuclei)
- **Mitochondria**: PK Mito Red → white tophat → Li threshold → cleanup
- **Whole cell**: nucleus-seeded watershed over a **DIC-aware** foreground map
  (flat-field correction + multi-scale DIC texture + gradient magnitude,
  weighted to retain the faint pale lamellae, unioned with mito signal),
  low threshold + morphological closing to fill low-contrast cytoplasm.

### Overlapping / contacting cells — how the border is defined
In 2D single-plane imaging, where two cells' thin lamellae overlap a pixel
can belong to both; this is **not resolvable from one 2D image**. We adopt
a **hard nucleus-seeded watershed partition**: every foreground pixel is
assigned to exactly one cell, and the border between two contacting cells
is the **watershed ridge equidistant between their nuclei** (the standard
convention, as in CellProfiler/Cellpose). To keep this honest, each cell
carries metadata flags so ambiguous cells can be filtered:
- `n_neighbors` — number of cells sharing a border
- `touches_neighbor` — True if the cell contacts another cell
- `touches_image_edge` — True if the cell is clipped by the frame
For area/shape-sensitive analyses, restrict to isolated, non-edge cells.
**The definitive fix for overlap is z-stack imaging** (optical sectioning
separates cells in 3D); image processing alone cannot fully resolve it.
These flags are metadata (`config.META_COLS`) and are excluded from all
ML/statistics.

## Features (per cell)
- **Nucleus**: area, perimeter, circularity, eccentricity, solidity, extent,
  elongation, envelope irregularity, GLCM texture (contrast/correlation/
  homogeneity/energy/entropy), integrated Hoechst (DNA-content proxy)
- **Cell**: area (2D — reported as 'volume' surrogate), elongation,
  eccentricity, solidity, DIC GLCM texture, nucleus:cytoplasm ratio,
  and contact metadata (`n_neighbors`, `touches_neighbor`, `touches_image_edge`)
- **Mitochondria**: footprint area, density/mass, integrated intensity,
  object count (fragmentation), mean form factor, mean aspect ratio,
  fragmentation index, skeleton length, branch count, branching index

## Scientific caveats (READ before writing the paper)
1. **n = 1 biological replicate.** Classifier accuracy describes this dish
   only; it is NOT evidence of a generalisable model. Need ≥3 replicates
   + replicate-level (grouped) cross-validation for publication.
2. **No membrane potential.** PK Mito Red is a mass/morphology dye, not
   ratiometric. `mito_intensity_proxy` is a labelled surrogate, NOT ΔΨm.
   For real ΔΨm use TMRM/JC-1.
3. **No ROS measurement.** No ROS probe in the experiment.
   `mito_stress_texture` is a texture proxy, NOT mitochondrial ROS.
   For real mtROS use MitoSOX.
4. **2D, single plane.** "Volume" = projected 2D area. Intensities come
   from 8-bit RGB renders → semi-quantitative only.

Set `MICRONS_PER_PIXEL` in `config.py` to convert pixel units to µm.
