# Canonical Field-Grouped Pipeline (`canonical_pipeline/`)

Implements the governed canonical analysis workflow, reusing the validated
low-level segmentation and feature primitives in `../pipeline/`.

## Methodological Design → Module Map

| Component | Purpose | Module |
|---|---|---|
| Single-cell crops | Single-cell crops feed deep image models | `extraction.py` (`_make_crop`) → `models_deep.py` |
| Canonical splits | ONE canonical field-grouped 5-fold split for ALL models; train-fold-only scaling | `governance.py` (consumed everywhere) |
| Robustness branch | Cellpose cross-method robustness alongside deterministic watershed | `extraction.py` & `../pipeline/seg_robustness.py` |
| Attrition & ablation | CONSORT attrition table; modality ablation on graph-eligible common subset | `extraction.py` (`consort_attrition.csv`), `models_features.py` |
| Illumination control | Per-field illumination/background normalization + intensity-free control RF | `normalization.py`, `models_features.py` |
| Cluster inference | Field-level Kruskal–Wallis, BH-FDR, Cliff's delta, field bootstrap CIs | `stats_inference.py` |
| Rewired null | Degree-preserving rewired null small-worldness (`graph_sigma_rewired`) | `extraction.py` |
| Redundancy & fusion | Spearman redundancy screen (`|rho| < 0.9`) and multi-modality fusion RF | `models_features.py` |
| Consolidated report | Caveats-first summary report and like-for-like leaderboard | `report.py` |
| Unsupervised space | Standardized UMAP landscape and pairwise centroid distances | `embedding.py` |
| Graph MLP | Standalone MLP trained exclusively on graph-topology descriptors | `models_features.py` |
| Senescence score | Isotonic-calibrated binary score + Youden threshold + field CIs | `senescence.py` |
| Acquisition metadata | Confocal / Airyscan acquisition metadata record (`ACQUISITION`) | `config.py` |

## Run

```bash
# from the repository root
python -m canonical_pipeline.run_all             # full (raw TIFFs required)
python -m canonical_pipeline.run_all --limit 2   # smoke test
```

## Outputs (`canonical_pipeline/output/`)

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
