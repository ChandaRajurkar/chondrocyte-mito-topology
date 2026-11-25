# GPU Crop-Protocol & Benchmark Suite (`gpu/`)

Implements canonical field-grouped GPU training for Vision Transformer (`ViT-B/16`), `ResNet18`, and `Vision-Mamba`, plus field-bootstrap stability / McNemar tests and Cellpose merge-vs-multinucleation adjudication. Historical early-v2 / legacy scripts from `gpu_mamba_package/` are archived under `gpu/legacy/`.

What this package implements:

1. **Protocol switch via env var** — no code edits between runs:
   `CROP_PROTOCOL` = `v2` (default, 256 px masked) | `unmasked` |
   `softmask` | `v1` (legacy). By default outputs go to `../results/gpu/<model>_<tag>/`
   (override via `CHONDRO_GPU_OUT`) so precomputed prediction arrays remain organized.
2. **QC filter** — `QC_FILTER=1` restricts training to the ~95% of cells
   passing the single-cell (merge-candidate) QC in
   `../data/canonical_qc.csv` (or `CHONDRO_DATA_DIR`).
3. **ResNet18 OOF predictions** — saves out-of-fold predictions for pairwise McNemar tests.
4. **`analyze_stability.py`** — OOF accuracy with field-bootstrap CIs +
   pairwise McNemar from any set of saved `*_predictions.npz` files (bundled under `../results/gpu/`).
5. **`cellpose_crosscheck.py`** — adjudicates fused-nucleus QC flags when raw paired
   unmasked/hardmask 256 px crops are extracted into `../data/`.

## WHICH CROP VERSION TO USE — decided: **v2**

**`CROP_PROTOCOL=v2` (256 px native, hard-masked) is the protocol of
record.** All headline numbers for the paper come from v2 runs. Reasons:
it removes the neighbour/background leakage channel (one well per
condition means context shares the label), it survived the X-gal and
brightness controls, and the CPU five-variant benchmark + literature
review (DeepProfiler vs Gupta/Moses/Lu) support masked as the honest
choice. The other protocols exist ONLY as controls:

| Protocol | Role | Run it? |
|---|---|---|
| `v2` | PRIMARY — all headline results | YES (steps 1, 2, 4) |
| `unmasked` | context-leakage control, one ViT run | YES (step 3) |
| `softmask` | middle-ground curiosity | NO (skip) |
| `v1` | legacy, already superseded | NO (skip) |

## Setup

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements_gpu.txt
# mamba-ssm / causal-conv1d NOT needed: train_mamba is optional (skip)
```

## WHAT TO RUN — exactly these 6 commands, in this order

Everything else in this package is optional. Total time: roughly 1–2 h
of GPU training plus minutes for the two analysis scripts.

```bash
cd gpu

# 1. PRIMARY model, primary protocol (requires extracted 256 px crops in ../data/crops_v2)
CROP_PROTOCOL=v2 python -m src.train_vit --all-folds

# 2. ResNet18 on primary protocol (needed for the McNemar test in step 5)
CROP_PROTOCOL=v2 python -m src.train_resnet18 --all-folds

# 3. The ONE control training run: unmasked ViT (quantifies context leakage)
CROP_PROTOCOL=unmasked python -m src.train_vit --all-folds

# 4. QC sensitivity: same as step 1 but excluding merge-candidate cells
CROP_PROTOCOL=v2 QC_FILTER=1 python -m src.train_vit --all-folds

# 5. Statistics (runs WITHOUT raw images using bundled ../results/gpu/*_predictions.npz!)
python analyze_stability.py --tag v2
python analyze_stability.py --tag unmasked

# 6. Merge-vs-multinucleation adjudication of flagged cells (requires Cellpose + extracted crops)
python cellpose_crosscheck.py --flagged-only
```

That is the complete required set. Each run prints its protocol and QC
state at startup and writes to its own `outputs/<model>_<tag>/` directory,
so you can verify from the first output line that the right crops loaded.

## Optional extras (only if you want them — not needed for the paper)

```bash
CROP_PROTOCOL=v2       python -m src.train_mamba --all-folds  # needs mamba-ssm
CROP_PROTOCOL=softmask python -m src.train_vit  --all-folds   # extra ablation row
python cellpose_crosscheck.py                                  # all 1054 cells
```

## What to bring back for analysis

The whole `outputs/` directory: every `*_report.txt`,
`*_predictions.npz`, `stability_*.txt` and `cellpose_crosscheck.csv`.

## Expected readings

- `unmasked` ViT OOF above `v2` ViT (0.629) quantifies context leakage at
  full scale; the CPU probe bounded it at ~4 pts.
- McNemar ViT vs ResNet under v2: expected NOT significant (architectures
  converged once the context shortcut was removed) — itself a reportable
  result.
- QC_FILTER run: expected within the +/-2-3 pt noise floor of the
  unfiltered v2 run.
- Cross-check: most fused-nucleus flags should resolve to either
  'merge_split_by_cellpose' (exclude) or 'multinucleated_candidate'
  (keep, report per-condition frequency as biology).

n = 1 biological replicate caveat applies to every number, as before.
