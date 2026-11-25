# Reproduction Guide

Every script should be executed from the **repository root** (except commands inside `gpu/`, where running from `gpu/` sets `-m src.*` cleanly).

## Mode A — Zero-Image Reproduction (Bundled Tabular Data + Saved `.npz` Predictions)

These commands require **no confocal TIFFs** and **no GPUs**; all inputs resolve automatically from `data/`, `crop_variants_study/`, and `results/gpu/`.

### 1. Canonical Field-Grouped Pipeline (`changed_architecture/`)

All primary tabular feature models, ablation comparisons, field-level statistics, calibrated senescence scores, UMAP projections, and consolidated summaries use `data/features_with_folds.csv` (or `changed_architecture/output/governance/features_with_folds.csv` if re-extracted):

```bash
python -m changed_architecture.models_features   # RF all/selected/intensity-free, MLP-graph, SHAP, 8-combo ablation
python -m changed_architecture.stats_inference   # Field-level Kruskal-Wallis, BH-FDR, Cliff's delta, field bootstrap CIs
python -m changed_architecture.senescence        # Binary inflammation vs senescence OOF ROC + isotonic calibration
python -m changed_architecture.embedding         # Standardized UMAP landscape + pairwise centroid distances
python -m changed_architecture.report            # Generates changed_architecture/output/report/REPORT.md
```

### 2. Primary Exploratory Pipeline & Architecture Diagrams (`pipeline/`)

All tabular downstream modules fall back to `data/single_cell_features.csv` (and `data/single_cell_features_cellpose.csv`, `data/senescence_scores.csv`, `data/final_selected_features.csv`, `data/rf_best_params.json`, `data/mlp_best_params.json`):

```bash
python -m pipeline.analyze                       # Univariate KW/Dunn stats, PCA/UMAP, baseline RF & SHAP
python -m pipeline.feature_selection             # Variance + correlation cluster + MI + RFECV consensus selection
python -m pipeline.graph_analysis                # Graph & spatial feature violin/bar/cluster/PCA comparisons
python -m pipeline.topology_analysis             # 3-group & 5-condition topology distributions + Dunn post-hoc
python -m pipeline.senescence_score              # Exploratory 13-feature / full binary inflammation-vs-senescence RF
python -m pipeline.grouped_cv                    # Random vs field-grouped 5-fold CV leakage audit
python -m pipeline.multimodal_fusion             # 7-modality ablation across nuclear, cell, mito, graph & spatial features
python -m pipeline.seg_robustness                # Watershed vs Cellpose feature-rank concordance (ICC, Spearman r)
python -m pipeline.contrastive_embedding         # Supervised UMAP phenotypic space + centroid distance matrix
python -m pipeline.optuna_tuning                 # Optuna Bayesian tuning for tabular RF & MLP (run with tabular stages)
python -m pipeline.draw_architectures            # Architectural schematics (output/figures/)
python -m pipeline.draw_graph_topology_architecture
python -m pipeline.model_comparison_fig
```

### 3. GPU Model Stability & McNemar Tests (`gpu/`)

Computes field-bootstrap 95% CIs, per-class F1, and pairwise McNemar tests over the saved canonical 5-fold OOF predictions under `results/gpu/`:

```bash
python gpu/analyze_stability.py --tag v2
python gpu/analyze_stability.py --tag unmasked
```

### 4. Publication Figures & Supplementary Statistical Analyses (`figures/`)

Outputs are written to `output/figures/` and `output/review_response/`:

```bash
python figures/fig2_workflow_architecture.py
python figures/fig11_senescence_score.py
python figures/fig12_crop_protocol.py            # Panels b–e from CSV/NPZ; panel a renders schematic if crop PNGs are absent
python figures/fig13_image_benchmark.py          # Primary image benchmark + CI & per-fold panels
python figures/fig14_framework_map.py
python figures/figS6_oof_confusions.py           # 6 normalized OOF confusion matrices
python figures/figS5_graph_topology_architecture.py  # Architecture schematic (+ microscopy tiles when raw TIFFs are present)
python figures/review_response_analyses.py       # Field-clustered OLS size-adjusted topology, paired bootstrap, per-arm tests (requires statsmodels)
```

---

## Mode B — Full Raw-TIFF & GPU Training Reproduction

Place the 5 confocal condition folders (`DMSO/`, `IL13/`, `TNFa/`, `H2o2/`, `bgal/`) at the repository root (plus `annotations/` if running segmentation IoU evaluation).

### Step 1: Segmentation & Feature Extraction
```bash
python -m pipeline.run_pipeline                  # Deterministic watershed segmentation + 65 features -> output/features/single_cell_features.csv
python -m changed_architecture.run_all --skip-deep  # Normalized canonical extraction, attrition, canonical_splits.csv & tabular models
```

### Step 2: Protocol-v2 Single-Cell Crop Generation & Quality Control
```bash
python -m changed_architecture.make_crops_v2     # 256 px native hard-masked crops -> data/crops_v2/ & canonical_manifest_v2.csv
python -m changed_architecture.make_crop_variants # unmasked, softmask, mask4ch -> data/crop_variants/
python crop_variants_study/single_cell_qc.py     # Merge-candidate & solidity flags -> crop_variants_study/canonical_qc.csv
python crop_variants_study/train_variant_benchmark.py  # 5-variant CPU CNN probe benchmark -> crop_variants_study/results*.csv
```

### Step 3: Canonical GPU Image Models (`gpu/`)
```bash
cd gpu
CROP_PROTOCOL=v2 python -m src.train_vit --all-folds
CROP_PROTOCOL=v2 python -m src.train_resnet18 --all-folds
CROP_PROTOCOL=unmasked python -m src.train_vit --all-folds
CROP_PROTOCOL=v2 QC_FILTER=1 python -m src.train_vit --all-folds
# Optional Mamba & softmask controls:
CROP_PROTOCOL=v2 python -m src.train_mamba --all-folds
CROP_PROTOCOL=softmask python -m src.train_vit --all-folds
# Adjudicate QC-flagged cells via Cellpose (requires cellpose):
python cellpose_crosscheck.py --flagged-only
```

### Step 4: Raw-Image / Crop-Dependent Figures
With raw TIFFs and extracted crops present:
```bash
python -m pipeline.fig3_montage                  # 5-condition representative segmentation montage
python -m pipeline.topology_representative_grid  # Figure 6 skeleton-to-graph representative grid
python figures/figS5_graph_topology_architecture.py  # Full Panel a microscopy + Panel b schematic
python figures/fig12_crop_protocol.py            # Full Panel a crop comparison + Panels b–e
python figures/figS8_gradcam_v2.py               # Protocol-v2 Grad-CAM saliency maps
```

---

## Script-to-Manuscript Mapping

| Manuscript Item | Generating Script / Data Source | Raw Images Required? |
|---|---|---|
| Method architecture schematics (Figs. 2, S1–S4) | `figures/fig2_workflow_architecture.py`, `pipeline/draw_architectures.py`, `pipeline/draw_graph_topology_architecture.py` | No |
| Segmentation & topology montages (Figs. 3, 6) | `pipeline/fig3_montage.py`, `pipeline/topology_representative_grid.py` | Yes |
| Graph topology architecture (Fig. S5) | `figures/figS5_graph_topology_architecture.py` | Panel `a`: Yes; Panel `b`: No |
| Quantitative topology, GNN, fusion, UMAP (Figs. 4–10) | `pipeline/topology_analysis.py`, `pipeline/graph_analysis.py`, `pipeline/gnn_classifier.py`, `pipeline/explain.py`, `pipeline/multimodal_fusion.py`, `pipeline/contrastive_embedding.py` | GNN scratch: Yes; tabular/UMAP/SHAP/fusion: No |
| Calibrated senescence score (Fig. 11) | `figures/fig11_senescence_score.py`, `changed_architecture/senescence.py` | No |
| Crop protocol, leakage & QC (Fig. 12) | `figures/fig12_crop_protocol.py`, `crop_variants_study/` | Panel `a` crop tiles: Yes; Panels `b–e`: No |
| Primary image benchmark (Fig. 13, Table 4) | `figures/fig13_image_benchmark.py`, `gpu/analyze_stability.py` | Scratch training: Yes; metric/CI/plot reproduction: No |
| Canonical OOF confusion matrices (Fig. S6) | `figures/figS6_oof_confusions.py` | No |
| Framework map (Fig. 14) | `figures/fig14_framework_map.py` | No |
| Protocol-v2 Grad-CAM saliency (Fig. S8) | `figures/figS8_gradcam_v2.py` | Yes (`crops_v2`) |
| Reviewer response tables & stats (Tables S5–S7) | `figures/review_response_analyses.py`, `changed_architecture/stats_inference.py` | No |
| Segmentation robustness vs Cellpose | `pipeline/seg_robustness.py` | No (uses bundled Cellpose CSV) |

