"""Figure 2: end-to-end analysis workflow and system architecture
(results-agnostic: no accuracies baked in; the figure names analysis products).

Output: output/figures/fig2_workflow_architecture.png
"""
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from common import save, plt

C_IN, C_SEG, C_FEAT, C_CROP = "#e3eefb", "#fbe9df", "#e0f5ec", "#fff3d6"
C_GOV, C_MOD, C_STAT, C_OUT = "#f1f0ec", "#ffffff", "#f1f0ec", "#fbe3ec"
E_IN, E_SEG, E_FEAT, E_CROP = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
E_GOV, E_STAT, E_OUT, INK = "#52514e", "#52514e", "#d55181", "#0b0b0b"

fig, ax = plt.subplots(figsize=(11, 8.2))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")


def box(x, y, w, h, title, body, fc, ec, tfs=8.2, bfs=6.6, lw=1.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=tfs,
            fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 4.4, body, ha="center", va="top", fontsize=bfs,
            color="#1f1f1f", linespacing=1.35)


def arrow(x0, y0, x1, y1, color="#52514e", style="-|>", lw=1.2, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, lw=lw,
                                 color=color, mutation_scale=11,
                                 connectionstyle=f"arc3,rad={rad}"))


# ---- row 1: acquisition -> segmentation -> (features | crops) + QC side branch
box(2, 82, 22, 15, "1  Acquisition",
    "LSM 980 Airyscan 2, 63×/1.4 oil\n5 conditions, 1 well each (n = 1 donor)\n"
    "~50 fields/condition, 248 analysed\nc1 PK Mito Red · c2 DIC · c3 Hoechst\n"
    "8-bit exports, single plane", C_IN, E_IN)
box(27, 82, 22, 15, "2  Deterministic segmentation",
    "Nuclei: Otsu + distance watershed\nMito: top-hat + Li threshold\n"
    "Cell: nucleus-seeded watershed on\nDIC texture + mito signal\n"
    "Calibrated on 10 annotated fields", C_SEG, E_SEG)
box(52, 82, 22, 15, "2b  QC & attrition (side branch)",
    "Cellpose cross-method robustness check\nMerge flags: nucleus DT peaks, area\n"
    "outlier, solidity, extra nuclei\nCellpose adjudication: merge vs\n"
    "multinucleated candidate · CONSORT counts", "#f7f7f5", "#9a9892")
box(77, 82, 21, 15, "Design caveat",
    "Condition ≡ well ≡ session\nAll results = within-experiment\n"
    "separability, not biological\ngeneralisation. Multi-donor\n"
    "replication required.", "#fff8f8", "#e34948", tfs=8, bfs=6.5)
arrow(24, 89.5, 27, 89.5); arrow(49, 89.5, 52, 89.5)

# ---- row 2: two data products
box(2, 62, 30, 15, "3a  Feature table (65 features / cell)",
    "Nuclear 16 · whole-cell 12 · mito morphometry 13\n"
    "Graph topology 16: skeleton → NetworkX graph\n(components, LCC, σ, efficiency, modularity …)\n"
    "Spatial mito–nucleus 8 (perinuclear density …)\n"
    "Computed on the exact cell mask (no crop)", C_FEAT, E_FEAT)
box(35, 62, 30, 15, "3b  Single-cell crops (image models)",
    "Protocol v2 (PRIMARY): 256 px native window,\n"
    "all pixels outside target mask (+5 px) zeroed\n"
    "Controls: unmasked 256 px · soft mask (×0.25)\n"
    "· legacy v1 (128→64 px, unmasked) · mask-as-4th-ch.\n"
    "Same cells, same folds for every variant", C_CROP, E_CROP)
box(68, 62, 30, 15, "3c  Mitochondrial skeleton graphs",
    "Per cell: nodes = junctions / endpoints\n"
    "edges = skeleton branches (length-weighted)\n"
    "Node features: degree, intensity, leaf, junction\n"
    "1,018 graph-eligible cells (PyTorch Geometric)", C_FEAT, E_FEAT)
arrow(17, 82, 17, 77); arrow(38, 82, 50, 77); arrow(45, 82, 83, 77)

# ---- row 3: governance
box(2, 50.5, 96, 8.5, "4  Data governance: one frozen canonical split for every model",
    "StratifiedGroupKFold (5 folds) grouped by imaging field · identical fold assignment consumed by all models · "
    "scalers fit on train folds only\nout-of-fold (OOF) over all 1,054 cells reported; the designated hold-out fold is shown only for provenance", C_GOV, E_GOV)
for xx in (17, 50, 83):
    arrow(xx, 62, xx, 59)

# ---- row 4: model lanes
box(2, 30, 30, 18.5, "5a  Interpretable feature models",
    "Random Forest (all / selected / intensity-free\ncontrol) + SHAP attribution\n"
    "Optuna-tuned RF and MLP (13 selected features)\n"
    "Binary RF: inflammation vs senescence →\ncontinuous senescence score (OOF)\n"
    "Modality ablation (5 modalities) · UMAP\n(unsupervised, no labels)", C_MOD, E_FEAT)
box(35, 30, 30, 18.5, "5b  Pixel deep models",
    "ViT-B/16 full fine-tune (ImageNet init, 224 px)\n"
    "ResNet18 transfer (128 px) · Vision-Mamba\n(from scratch, patch 8, 128 px)\n"
    "Small CNN probe (96 px): cropping ablation\nover five policies; channel ablation\n"
    "(mito / nucleus / DIC) under protocol v2\n"
    "QC sensitivity run on QC-passed cells", C_MOD, E_CROP)
box(68, 30, 30, 18.5, "5c  Graph models",
    "Tabular: RF / MLP on 24 graph + spatial\ndescriptors\n"
    "End-to-end GNNs on skeleton graphs:\nGAT (4 heads) · GCN · GraphSAGE\n"
    "Three-group topology statistics\n(control / inflammation / senescence)", C_MOD, E_FEAT)
for xx in (17, 50, 83):
    arrow(xx, 51.5, xx, 48.5)

# ---- row 5: inference
box(2, 18.5, 96, 8.5, "6  Statistical inference (cluster-aware)",
    "Field-cluster bootstrap 95% CIs (2,000 resamples) · paired McNemar tests on identical OOF cells · Kruskal–Wallis + BH-FDR\n"
    "Cohen's d / Cliff's δ with field-level CIs · measured reproducibility floor (CPU vs GPU, 2–3 pts) · fold-0 optimism quantified (~7 pts)", C_STAT, E_STAT)
for xx in (17, 50, 83):
    arrow(xx, 30, xx, 27)

# ---- row 6: outputs
outs = [("Mitochondrial topology phenotype",
         "senescence-specific network collapse;\ninflammation preserves wiring"),
        ("Single-cell senescence score",
         "SA-β-gal-anchored P(senescence);\nper-condition burden + heterogeneity"),
        ("Image-model benchmark",
         "masked-protocol OOF leaderboard;\ncontext-leakage bound; architecture\nconvergence test"),
        ("Protocol & QC report",
         "cropping ablation; merge QC;\nmultinucleation adjudication")]
for i, (t, b) in enumerate(outs):
    x = 2 + i * 24.25
    box(x, 2, 23, 14.5, t, b, C_OUT, E_OUT, tfs=7.6, bfs=6.3)
    arrow(x + 11.5, 19.5, x + 11.5, 16.5, color=E_OUT)
ax.text(50, 99.5, "Single-cell inflammation-vs-senescence phenotyping: analysis workflow",
        ha="center", va="top", fontsize=10.5, fontweight="bold", color=INK)
save(fig, "fig2_workflow_architecture.png")
