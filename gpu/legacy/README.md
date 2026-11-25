# Legacy GPU Training Scripts (`gpu/legacy/`)

These scripts (`train_vit.py`, `train_mamba.py`, `train_cnn_optuna.py`, `requirements_mamba.txt`, `README_MAMBA.md`) preserve the earlier v1/exploratory crop-based GPU runs referenced for historical provenance in the manuscript.

They expected pre-packed numpy crop archives (`cell_crops*.npz`, excluded from this public repository) and are **superseded** by the canonical field-grouped protocol-v2 training suite under `gpu/src/` (`CROP_PROTOCOL=v2`, 256 px hard-masked native crops).

