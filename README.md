# Chondrocyte Mitochondrial & Nuclear Morphometry + Network Topology

Code and derived non-image tables accompanying the manuscript:

> **Single-cell mitochondrial and nuclear morphometry distinguishes inflammation from senescence in human chondrocytes**

## What Is Included (and Confidentiality Scope)

To protect unpublished microscopy acquisitions and clinical/experimental assets, this public reproducibility package **excludes**:
- Raw four-channel confocal/Airyscan TIFF micrographs (`DMSO/`, `IL13/`, `TNFa/`, `H2o2/`, `bgal/`) and manual annotations (`annotations/`).
- Extracted single-cell image crops (`*.png`, `*.npy`, `cell_crops*.npz`), segmentation overlays, and trained weight checkpoints (`*.pt`, `*.pth`).
- The interactive web application (`app/`).

Instead, this repository supports **two full workflows**:
1. **Zero-image reproduction (works immediately out of the box):** Uses the bundled single-cell feature tables (`data/single_cell_features.csv`, `data/features_with_folds.csv`), QC/Cellpose tables (`data/canonical_qc.csv`, `results/gpu/cellpose_crosscheck.csv`), and saved out-of-fold prediction matrices (`results/gpu/*/*.npz`) to verify all statistical tests, feature-based machine learning models, stability/McNemar analyses, senescence scoring, and summary figures.
2. **Full from-TIFF & GPU reproduction:** When the raw TIFF directories (`DMSO/`, `IL13/`, `TNFa/`, `H2o2/`, `bgal/`) are placed at the repository root (or mounted via symlink), the full pipeline regenerates watershed/Cellpose masks, extracts all morphometric + network-topology features, exports 256 px native single-cell crops (`changed_architecture/make_crops_v2.py`), and retrains all deep image models (`gpu/`).

## Repository Structure

```text
.
├── README.md
├── REPRODUCE.md                 # Script-to-manuscript Figure/Table traceability guide
├── LICENSE                      # MIT License
├── CITATION.cff
├── requirements.txt
├── data/                        # Non-image CSV/JSON feature tables, manifests, QC flags & splits
├── results/
│   └── gpu/                     # Saved OOF .npz prediction arrays, reports & Cellpose cross-check
├── pipeline/                    # Deterministic segmentation, 65-feature & graph extraction, downstream ML
├── changed_architecture/        # Canonical field-grouped 5-fold pipeline, QC/attrition, crop v2, CPU models
├── crop_variants_study/         # Cropping-protocol ablation (unmasked / v1 / softmask / hardmask / mask4ch) & merge QC
├── gpu/                         # Canonical GPU ViT-B/16, ResNet18 & Vision-Mamba training + stability/McNemar tests
│   ├── src/                     # Primary protocol-v2 training scripts (CROP_PROTOCOL, QC_FILTER env switches)
│   └── legacy/                  # Historical early-v1/v2 GPU scripts archived for provenance
└── figures/                     # Publication figure scripts (Figures 2, 11–14, S5–S8) & response-to-comments stats
```

## Quick Start

### 1. Environment Setup

Tested on Python 3.9–3.12:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Optional extras:
- **CUDA Vision-Mamba & GPU training**: see [gpu/requirements_gpu.txt](gpu/requirements_gpu.txt) (on CPU, `changed_architecture/cpu_mamba.py` provides a pure-PyTorch selective scan block).
- **Cellpose segmentation cross-check**: `pip install cellpose>=2.2` (required only by `pipeline/cellpose_compare.py`, `pipeline/multinucleation.py`, and `gpu/cellpose_crosscheck.py`).

### 2. Run Zero-Image Reproduction (No Raw Images Required)

```bash
# Governed canonical 5-fold pipeline (RF, ablation, SHAP, field-level stats, senescence score, UMAP, report)
python -m changed_architecture.models_features
python -m changed_architecture.stats_inference
python -m changed_architecture.senescence
python -m changed_architecture.embedding
python -m changed_architecture.report

# Classical downstream analyses from bundled data/single_cell_features.csv
python -m pipeline.analyze
python -m pipeline.graph_analysis
python -m pipeline.topology_analysis
python -m pipeline.senescence_score
python -m pipeline.grouped_cv
python -m pipeline.seg_robustness
python -m pipeline.multimodal_fusion

# GPU image-model stability & McNemar comparisons from bundled results/gpu/*/*.npz
python gpu/analyze_stability.py --tag v2
python gpu/analyze_stability.py --tag unmasked

# Publication figures & supplementary statistical checks (outputs under output/figures/)
python figures/fig2_workflow_architecture.py
python figures/fig11_senescence_score.py
python figures/fig12_crop_protocol.py
python figures/fig13_image_benchmark.py
python figures/fig14_framework_map.py
python figures/figS6_oof_confusions.py
python figures/figS5_graph_topology_architecture.py
python figures/review_response_analyses.py
```

See [REPRODUCE.md](REPRODUCE.md) for the complete mapping from every manuscript figure and table to its corresponding module, plus full raw-TIFF & GPU training commands.

## Methodological & Study Scope Notes

- **Experimental design**: Data represent `n = 1` biological replicate across five treatment arms (`DMSO`, `IL13`, `TNFa`, `H2o2`, `bgal`), with one well per arm. All classification metrics use strict field-grouped splits (`StratifiedGroupKFold`, `SEED = 980`) and quantify within-experiment phenotypic separability rather than multi-donor clinical generalizability.
- **Dye/channel semantics**: Confocal images are exported 8-bit RGB renders (`_c1.tif` PK Mito Red, `_c2.tif` DIC brightfield, `_c3.tif` Hoechst). Consequently, intensity and GLCM texture features are semi-quantitative proxies (`mito_intensity_proxy`, `mito_stress_texture`) rather than absolute ratiometric membrane potential or ROS measurements.
- **2D topology**: Mitochondrial skeletons and NetworkX graphs are computed on single-plane 2D masks (`graph_n_nodes >= 3` eligibility criterion).

## Citation & License

- **License**: Released under the [MIT License](LICENSE).
- **Citation**: See [CITATION.cff](CITATION.cff).

