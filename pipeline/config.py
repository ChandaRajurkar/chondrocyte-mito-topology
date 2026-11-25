"""
Central configuration for the chondrocyte imaging pipeline.

Dataset: 20260513_980_Extraction
Each microscope field is a folder containing 4 exported RGB TIFFs:
    <name>_c1.tif    -> mitochondria  (PK Mito Red,  red channel)
    <name>_c2.tif    -> DIC brightfield (grayscale)
    <name>_c3.tif    -> nucleus        (Hoechst,      blue channel)
    <name>_c1-3.tif  -> overlay composite (not used for measurement)

Conditions:
    DMSO  -> vehicle control
    IL13  -> Th2 / alternative-activation inflammation
    TNFa  -> NF-kB pro-inflammatory
    H2o2  -> oxidative-stress senescence
    bgal  -> H2O2 + SA-beta-gal (senescence positive control / validation)

IMPORTANT scientific caveats (do not over-claim in the paper):
  * Images are 8-bit RGB *renders*, not raw 16-bit -> intensities are
    semi-quantitative only.
  * PK Mito Red is a mass/morphology dye, NOT a potentiometric dye.
    `mito_intensity_proxy` is reported as a rough surrogate, it is NOT
    a validated membrane-potential (delta-Psi-m) measurement.
  * There is NO ROS probe in this experiment -> mitochondrial ROS is
    NOT measured. A texture-based `mito_stress_texture` proxy is provided
    but must NOT be labelled as ROS.
  * Imaging is single-plane 2D -> cell "volume" is reported as 2D area.
"""
from pathlib import Path

# ----------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent          # dataset / repo root
DATA_DIR = ROOT / "data"
OUTPUT = ROOT / "output"
MASK_DIR = OUTPUT / "masks"
QC_DIR = OUTPUT / "qc_overlays"
FEATURE_DIR = OUTPUT / "features"
ANALYSIS_DIR = OUTPUT / "analysis"


def resolve_data(primary: Path, fallback_name: str = None) -> Path:
    """Return ``primary`` if generated locally, else bundled file in ``data/``."""
    if primary.exists():
        return primary
    alt = DATA_DIR / (fallback_name or primary.name)
    return alt if alt.exists() else primary

CONDITIONS = ["DMSO", "IL13", "TNFa", "H2o2", "bgal"]

# Columns that are metadata, NOT modelling features (excluded from ML/stats)
META_COLS = ["n_neighbors", "touches_neighbor", "touches_image_edge"]

# Map condition -> biological label used for modelling
CONDITION_GROUP = {
    "DMSO": "control",
    "IL13": "inflammation",
    "TNFa": "inflammation",
    "H2o2": "senescence",
    "bgal": "senescence",   # SA-beta-gal positive control
}

# Channel filename suffixes
SUF_MITO = "_c1.tif"
SUF_DIC = "_c2.tif"
SUF_NUC = "_c3.tif"
SUF_OVERLAY = "_c1-3.tif"

# ----------------------------------------------------------------------
# Physical scale. These are exported renders without reliable metadata,
# so default is pixels. If you know the objective calibration, set
# MICRONS_PER_PIXEL and all *_um columns become physically meaningful.
MICRONS_PER_PIXEL = None        # e.g. 0.0759 for LSM980 Airyscan 63x; None -> pixel units

# ----------------------------------------------------------------------
# Segmentation parameters (tune in pipeline/segmentation.py if needed)
NUC_MIN_AREA = 80          # px, drop debris smaller than this
NUC_MAX_AREA = 60000       # px, drop merged/garbage blobs
NUC_GAUSS_SIGMA = 1.5
MITO_TOPHAT_RADIUS = 6     # px, background flattening for mito
MITO_MIN_OBJ = 3           # px, drop single-pixel mito noise
CELL_MIN_AREA = 400        # px, min whole-cell area
# Cell watershed params — TUNED against 10 manual masks (tune_watershed.py):
# raised F1 0.21->0.54, IoU 0.25->0.58 vs the original defaults.
CELL_FG_THRESH_FACTOR = 0.20  # x Otsu; lower keeps faint DIC cytoplasm
CELL_CLOSE_RADIUS = 5      # px, morphological closing to fill pale lamellae
CELL_TEX_W = 1.0           # weight of DIC texture in foreground map
CELL_GRAD_W = 0.6          # weight of DIC gradient in foreground map

# Cell-segmentation backend: "watershed" (ours) or "cellpose"
SEG_METHOD = "watershed"   # overridden per-run by run_pipeline --method
CELLPOSE_DIAMETER = 110    # px, approx chondrocyte size for Cellpose
