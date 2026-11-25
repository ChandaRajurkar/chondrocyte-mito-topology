# Changed Architecture — Revised Pipeline

Implements the revised computational architecture from
`../architecture_editorial_review.md` (Part D skeleton). Reuses the validated
extraction primitives in `../pipeline/` (segmentation, base features); all
architectural fixes are new code in this directory.

## Review item → module map

| Review item | Fix | Module |
|---|---|---|
| A1 | Crops (not features) feed deep models | `extraction.py` (`_make_crop`) → `models_deep.py` |
| A2 | ONE canonical field-grouped split for ALL models; scalers fit on train folds only | `governance.py` (consumed everywhere) |
| A3 | Cellpose check reframed as side-branch robustness, not "zero bias" | `extraction.py` docstring; side branch stays in `../pipeline/seg_robustness.py` |
| A4 | CONSORT attrition table; ablation on graph-eligible common subset | `extraction.py` (`consort_attrition.csv`), `models_features.py` |
| A5 | Per-field illumination/background normalization before everything | `normalization.py` |
| A6 | Field-level (cluster-aware) stats, BH-FDR, effect sizes, field bootstraps | `stats_inference.py` |
| A7 | Degree-preserving rewired null for small-world sigma + LCC-size covariate | `extraction.py` (`sigma_rewired`) |
| A8 | Redundancy screen before RF; ablation reconciles "top features vs fusion" | `models_features.py` |
| B1/B2 | Results-agnostic report; explicit model→claim mapping | `report.py` |
| B3 | Precise naming (plain UMAP), standardized space for distances | `embedding.py` |
| B4 | "GNN" renamed MLP-on-graph-descriptors | `models_features.py` |
| B6 | Calibrated senescence score + explicit Youden threshold + field CIs | `senescence.py` |
| B7 | Acquisition metadata (MIACME placeholders) | `config.py` (`ACQUISITION`) |

## Run

```bash
# from the project root (the folder containing DMSO/, IL13/, pipeline/ ...)
.venv/Scripts/python.exe -m changed_architecture.run_all             # full
.venv/Scripts/python.exe -m changed_architecture.run_all --limit 2   # smoke
```

## Outputs (`changed_architecture/output/`)

- `features/single_cell_features.csv` — per-cell features incl. `graph_sigma_rewired`, `graph_lcc_n_nodes`, `crop_path`
- `features/consort_attrition.csv` — per-condition attrition at every step
- `governance/canonical_splits.csv` — THE split; GPU ViT/Mamba re-runs must consume it
- `models/` — RF (all/selected), MLP-graph, SHAP, ablation, confusions
- `deep/` — small CNN on crops, same hold-out fold as the feature models
- `stats/` — field-level KW+FDR, Cliff's delta, headline bootstrap CIs
- `senescence/` — calibrated score, ROC, threshold, per-condition CIs
- `embedding/` — UMAP landscape + standardized centroid distances
- `report/REPORT.md` — consolidated, caveats-first report and like-for-like leaderboard

## Known limitations carried forward

n = 1 biological replicate; 2D single-plane topology; 8-bit exported renders;
DIC-watershed cell boundaries are approximate. Full-scale GPU ViT-B/16,
ResNet18, and Vision-Mamba runs are implemented in `../gpu/` (with earlier
exploratory scripts archived under `../gpu/legacy/`) and join the canonical
splits cleanly. When raw confocal TIFFs are omitted, downstream modules
(`governance`, `models_features`, `stats_inference`, `senescence`,
`embedding`, `report`) automatically fall back to `../data/features_with_folds.csv`.
