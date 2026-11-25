"""Shared constants for the GPU crop-protocol benchmark package.

  - CROP_PROTOCOL now selects among v1 / v2 / unmasked / softmask
    (mask4ch was rejected empirically in the CPU benchmark and is omitted)
  - QC_FILTER optionally restricts training to qc_single cells from
    data/canonical_qc.csv (sensitivity analysis at full model scale)
Both are environment variables so no code edit is needed between runs:
    CROP_PROTOCOL=unmasked QC_FILTER=0 python -m src.train_vit --all-folds
"""
import os
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent      # gpu/
REPO_ROOT = PKG.parent
DATA_DIR = Path(os.environ.get("CHONDRO_DATA_DIR", REPO_ROOT / "data"))
OUT_DIR = Path(os.environ.get("CHONDRO_GPU_OUT", REPO_ROOT / "results" / "gpu"))

CONDITIONS = ["DMSO", "IL13", "TNFa", "H2o2", "bgal"]
CONDITION_GROUP = {"DMSO": "control", "IL13": "inflammation", "TNFa": "inflammation",
                   "H2o2": "senescence", "bgal": "senescence"}
GROUPS = ["control", "inflammation", "senescence"]

SEED = 980
N_FOLDS = 5
HOLDOUT_FOLD = 0          # SAME fold as every previous leaderboard

# ----------------------------------------------------------------------
# Crop protocol. All variants share the SAME canonical cells and folds;
# only window/masking/stored-resolution differ:
#   v1        128 px window -> 64 px stored, unmasked   (legacy)
#   v2        256 px native, non-target cells hard-zeroed (PRIMARY)
#   unmasked  256 px native, context kept  (context-leakage control)
#   softmask  256 px native, background x0.25
_PROTOCOLS = {
    "v1": (DATA_DIR / "canonical_manifest.csv", DATA_DIR / "crops", 64),
    "v2": (DATA_DIR / "canonical_manifest_v2.csv", DATA_DIR / "crops_v2", 256),
    "unmasked": (DATA_DIR / "crop_variants/manifest_unmasked.csv",
                 DATA_DIR / "crop_variants/unmasked", 256),
    "softmask": (DATA_DIR / "crop_variants/manifest_softmask.csv",
                 DATA_DIR / "crop_variants/softmask", 256),
}
CROP_PROTOCOL = os.environ.get("CROP_PROTOCOL", "v2")
assert CROP_PROTOCOL in _PROTOCOLS, f"CROP_PROTOCOL must be one of {list(_PROTOCOLS)}"
MANIFEST, CROP_DIR, CROP_SIZE = _PROTOCOLS[CROP_PROTOCOL]

# model input sizes (v1 crops are upsampled 64->these; all 256 protocols
# are downsampled, never up)
VIT_INPUT = 224
RESNET_INPUT = 128 if CROP_SIZE >= 128 else 64
MAMBA_INPUT = 128 if CROP_SIZE >= 128 else 64

# ----------------------------------------------------------------------
# Optional single-cell QC filter (merge-candidate exclusion).
# QC_FILTER=1 keeps only qc_single cells from data/canonical_qc.csv
# (~95% of cells; CPU sensitivity showed shifts within the noise floor).
QC_FILTER = os.environ.get("QC_FILTER", "0") == "1"
QC_FILE = DATA_DIR / "canonical_qc.csv"

# every run writes to its own output directory, e.g. outputs/vit_unmasked,
# outputs/vit_v2_qc -- previous results are never overwritten
RUN_TAG = CROP_PROTOCOL + ("_qc" if QC_FILTER else "")
