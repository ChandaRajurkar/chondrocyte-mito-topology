# GPU Package — Complete Model Training Suite (v2 — 256px crops)

Self-contained package for running **all GPU-dependent model training** in one trip.
Copy this entire `gpu_mamba_package/` folder to the GPU machine and follow the steps below.

> **⚠️ v2 Update**: Crop window increased from 128→256 px to capture full cell bodies
> (mean cell diameter ≈ 187 px). Previous crops were truncating 71.6% of cells.

---

## Contents

| File/Dir | Size | Description |
|----------|------|-------------|
| `cell_crops.npz` | ~145 MB | 1054 pre-extracted crops **(3×224×224)** for ViT & Mamba |
| `cnn_crops/` | ~200 MB | 1054 crops **(128×128×3)** for CNN Optuna tuning |
| `crop_manifest.csv` | 77 KB | Crop metadata (condition, field, cell_id, path) |
| `train_vit.py` | ~6 KB | ViT-B/16 transfer learning (+ focal loss option) |
| `train_mamba.py` | ~8 KB | Vision-Mamba training (+ focal loss option) |
| `train_cnn_optuna.py` | ~18 KB | CNN Optuna tuning + Focal Loss |
| `requirements_mamba.txt` | - | Python dependencies |

**Total package size: ~345 MB** (can compress to ~200 MB with zip)

---

## What Changed (v2)

| Parameter | v1 (old) | v2 (new) | Reason |
|-----------|----------|----------|--------|
| **cell_crops.npz** crop size | 3×112×112 | **3×224×224** | Captures full cell; matches ViT native input |
| **cnn_crops** crop size | 64×64×3 | **128×128×3** | Doubled for better spatial detail |
| **Crop window** | 128 px | **256 px** | Mean cell diameter is 187 px; old window clipped 71.6% of cells |
| **ViT input** | 112→224 (upscaled) | **224 native** | No quality loss from double-resize |
| **Mamba patch size** | 8 px | **16 px** | Keeps 14×14=196 tokens (same as ViT) |
| **Mamba batch size** | 64 | **32** | Larger images need more GPU memory |

---

## STEP 1 — Environment Setup (GPU machine, one time)

```bash
# 1. PyTorch with CUDA (match your CUDA version, e.g. cu121):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Verify GPU is available:
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0))"
# Must print: CUDA: True | <your GPU name>

# 2. Install other dependencies:
pip install optuna scikit-learn numpy matplotlib

# 3. For Mamba only (needs nvcc + ninja to compile CUDA kernels):
pip install ninja
pip install causal-conv1d>=1.2.0
pip install mamba-ssm
# If mamba-ssm fails: pip install mamba-ssm --no-build-isolation
```

---

## STEP 2 — Run ALL Models

From inside this folder (where `cell_crops.npz` and `cnn_crops/` are present):

### A) CNN Optuna Tuning + Focal Loss (~15-20 min on GPU)
```bash
python train_cnn_optuna.py --trials 50 --epochs 25
```
This runs 3 variants:
- **Baseline CNN** (default params, 128×128 input)
- **Optuna-Tuned CNN** (50 Bayesian optimization trials)
- **Focal Loss CNN** (gamma=2, focuses on hard classes IL-13 & H₂O₂)

### B) ViT-B/16 Transfer Learning (~5-10 min on GPU)
```bash
# Standard (recommended first):
python train_vit.py --epochs 25
cp -r vit_out vit_out_standard

# With focal loss:
python train_vit.py --epochs 25 --focal
cp -r vit_out vit_out_focal
```

### C) Vision-Mamba (~5-10 min on GPU)
```bash
# Standard:
python train_mamba.py --epochs 50
cp -r mamba_out mamba_out_standard

# With focal loss:
python train_mamba.py --epochs 50 --focal
cp -r mamba_out mamba_out_focal
```

### Run Everything at Once (copy-paste this block):
```bash
echo "=== CNN Optuna + Focal ===" && \
python train_cnn_optuna.py --trials 50 --epochs 25 && \
echo "=== ViT (standard) ===" && \
python train_vit.py --epochs 25 && \
cp -r vit_out vit_out_standard && \
echo "=== ViT (focal) ===" && \
python train_vit.py --epochs 25 --focal && \
cp -r vit_out vit_out_focal && \
echo "=== Mamba (standard) ===" && \
python train_mamba.py --epochs 50 && \
cp -r mamba_out mamba_out_standard && \
echo "=== Mamba (focal) ===" && \
python train_mamba.py --epochs 50 --focal && \
cp -r mamba_out mamba_out_focal && \
echo "=== ALL DONE ==="
```

---

## STEP 3 — Send Back Results

Copy these folders/files back to the main machine:

```
cnn_tuning_out/          # CNN Optuna + Focal Loss outputs
vit_out_standard/        # ViT standard
vit_out_focal/           # ViT focal loss
mamba_out_standard/      # Mamba standard
mamba_out_focal/         # Mamba focal loss
```

Key files needed:
- `cnn_tuning_out/cnn_best_params.json`
- `cnn_tuning_out/cnn_tuned_report.txt`
- `cnn_tuning_out/cnn_focal_report.txt`
- `cnn_tuning_out/cnn_comparison.png`
- `vit_out*/vit_report.txt`
- `vit_out*/vit_confusion.png`
- `mamba_out*/mamba_report.txt`
- `mamba_out*/mamba_confusion.png`

---

## What to Expect (v2 crops — improved coverage)

| Model | v1 5-class Acc | Expected v2 Acc | Notes |
|-------|:-:|:-:|-------|
| CNN Baseline | 0.66 | ~0.68-0.72 | Sees full cell with 128px |
| CNN Optuna-Tuned | ~0.70 | ~0.72-0.76 | Optimized hyperparameters |
| CNN Focal Loss | ~0.71 | ~0.73-0.77 | Better IL-13 & H₂O₂ |
| ViT-B/16 (standard) | 0.71 | ~0.73-0.77 | Native 224px, no upscale artifacts |
| ViT-B/16 (focal) | ~0.73 | ~0.75-0.79 | Expected best model |
| Vision-Mamba | 0.65 | ~0.67-0.72 | Patch 16, no pretraining |
| Vision-Mamba (focal) | ~0.67 | ~0.69-0.73 | Modest improvement |

> **Key improvement**: The biggest gains should be in **peripheral mito features** (senescence markers) and **cell boundary morphology** (inflammation vs control), since those were being clipped in v1.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `torch.cuda.is_available()` is False | Check CUDA installation, match PyTorch to CUDA version |
| `mamba-ssm` build fails | Install `ninja`, ensure CUDA toolkit; try `--no-build-isolation` |
| Out of GPU memory | Reduce batch size in script (already reduced for v2) |
| `ModuleNotFoundError: optuna` | Run `pip install optuna` |
| CNN crops not found | Ensure `cnn_crops/` dir is present alongside the script |
| ViT download hangs | Pre-download: `python -c "import torchvision.models as m; m.vit_b_16(weights='IMAGENET1K_V1')"` |
