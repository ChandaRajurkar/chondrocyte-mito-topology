"""
Stage 1 — Input & acquisition configuration for the REVISED architecture.

Implements review items:
  B7  : acquisition metadata surfaced (MIACME placeholders below)
  A5  : the condition<->well<->session confound is recorded here as a
        first-class design note; downstream reports must describe results
        as WITHIN-EXPERIMENT separability (n = 1 biological replicate).
  Minor-4 : seeds and parameters centralised for reproducibility.

This package intentionally REUSES the validated low-level extraction
primitives from `pipeline/` (segmentation, base features); everything
architectural (normalization, QC/attrition, governance, models, stats,
outputs) is new code in this directory.
"""
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent                       # project root containing data/, pipeline/, etc.
DATA_DIR = ROOT / "data"

OUT = PKG / "output"
FEAT_DIR = OUT / "features"
QC_DIR = OUT / "qc"
CROP_DIR = OUT / "crops"
SPLIT_DIR = OUT / "governance"
MODEL_DIR = OUT / "models"
STATS_DIR = OUT / "stats"
SENES_DIR = OUT / "senescence"
EMBED_DIR = OUT / "embedding"
DEEP_DIR = OUT / "deep"
REPORT_DIR = OUT / "report"

# ----------------------------------------------------------------------
# Reproducibility
SEED = 980
N_FOLDS = 5          # canonical StratifiedGroupKFold (grouped by field)
HOLDOUT_FOLD = 0     # like-for-like hold-out fold used by ALL model families

# ----------------------------------------------------------------------
# Experimental design
CONDITIONS = ["DMSO", "IL13", "TNFa", "H2o2", "bgal"]
CONDITION_GROUP = {
    "DMSO": "control",
    "IL13": "inflammation",
    "TNFa": "inflammation",
    "H2o2": "senescence",
    "bgal": "senescence",     # H2O2 insult, SA-beta-gal-confirmed subpopulation
}
# Binary senescence-score labels (DMSO is scored but never used for fitting)
BINARY_LABELS = {"IL13": 0, "TNFa": 0, "H2o2": 1, "bgal": 1}

# DESIGN NOTE (review A5): one well per condition, n = 1 donor. Condition is
# perfectly confounded with well / staining batch / imaging session. Per-field
# normalization (normalization.py) mitigates illumination artifacts, but all
# results remain within-experiment separability.
N_BIOLOGICAL_REPLICATES = 1

# ----------------------------------------------------------------------
# Acquisition metadata (review B7, MIACME). Fill from microscope logs.
ACQUISITION = dict(
    microscope="Zeiss LSM 980 with Airyscan",
    stains=dict(mito="PK Mito Red (mass/morphology dye, NOT potentiometric)",
                nucleus="Hoechst 33342",
                cell="DIC brightfield"),
    objective="[TO FILL: e.g. 63x/1.4 Oil]",
    numerical_aperture=None,             # [TO FILL]
    microns_per_pixel=None,              # [TO FILL] -> None = pixel units
    bit_depth="8-bit RGB export (semi-quantitative intensities)",
    z="single plane (2D projection; see graph-topology caveat, review B5)",
)

# ----------------------------------------------------------------------
# Feature-table metadata columns (never used as model inputs)
META_COLS = ["condition", "group", "field", "cell_id", "fold",
             "n_neighbors", "touches_neighbor", "touches_image_edge",
             "crop_path"]

MODALITY_PREFIXES = {
    "nuclear": "nuc_",
    "cell": "cell_",
    "mito_morph": "mito_",
    "graph": "graph_",
    "spatial": "spatial_",
}

# ----------------------------------------------------------------------
# Stage parameters
CROP_SIZE_PX = 128       # raw crop side centred on the cell
CROP_OUT = 64            # resized crop fed to deep models

# Crop protocol v2 (make_crops_v2.py) — response to CROP_AUDIT.md:
# 256 px window (covers the 95th-percentile cell), stored at NATIVE
# resolution (no destructive 2x downsampling), all pixels outside the
# target cell's mask hard-zeroed (mask dilated to keep membrane context).
# v1 constants above are kept untouched so the published v1 leaderboard
# remains reproducible; v2 is a separate, versioned protocol.
CROP_V2_WINDOW = 256
CROP_V2_MASK_DILATE_PX = 5

# Channel order for RGB crops. MUST match pipeline/cnn_benchmark.py
# ([mito, nucleus, DIC]) so crops are comparable to the validated pipeline:
# R = mito network, G = nucleus, B = DIC. Putting DIC in G swamps the image.
CROP_CHANNEL_ORDER = ("mito", "nuc", "dic")

# ----------------------------------------------------------------------
# Normalization policy (revised after ground-truth validation, 2026-09-18).
#
# Per-field normalization was introduced for review item A5 (well/illumination
# confound). Validated against the 10 manual masks it DEGRADED segmentation:
#   detection F1@IoU0.5   raw 0.542  ->  normalized 0.423
#   total cells (GT 48)   raw 45     ->  normalized 58   (over-split nuclei)
# Cause: background subtraction sharpens intra-nuclear chromatin texture, which
# creates extra distance-transform maxima and splits single nuclei; it also
# double-corrects the mito channel (segment_mito already applies white top-hat)
# and rescales dim (bgal) fields more than bright ones -- a condition-dependent
# gain that attenuates the very fragmentation signal being measured.
#
# Segmentation and features therefore run on RAW channels, matching the
# ground-truth-validated pipeline. The A5 confound is instead addressed
# downstream by INTENSITY_FREE_CONTROL below: a model refit without any
# intensity-derived feature, which cannot exploit per-well illumination.
NORMALIZE_FOR_SEGMENTATION = False
NORMALIZE_FOR_CROPS = False

# Substrings identifying intensity-derived features, excluded from the
# illumination-robustness control model (review A5). Including "density"
# keeps exact parity with the published 47-feature control run in REPORT.md
# (excluding "density" retains 4 structural density descriptors -> 51 features).
INTENSITY_FEATURE_MARKERS = ("intensity", "glcm", "stress_texture", "density",
                             "integrated")
QC_OVERLAYS_PER_COND = 3 # save QC overlays for the first N fields per condition

GRAPH_MIN_NODES = 3      # graph-eligibility threshold (drives attrition table)
SIGMA_NULLS = 5          # degree-preserving rewired nulls per cell (review A7)

REDUNDANCY_RHO = 0.90    # |Spearman| threshold for the redundancy screen (A8)
N_BOOT = 1000            # bootstrap resamples over FIELDS (review A6)


def ensure_dirs():
    for d in (OUT, FEAT_DIR, QC_DIR, CROP_DIR, SPLIT_DIR, MODEL_DIR,
              STATS_DIR, SENES_DIR, EMBED_DIR, DEEP_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)
