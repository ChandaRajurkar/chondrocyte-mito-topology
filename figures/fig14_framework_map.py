"""Figure 14: model × dataset × outcome framework. A matrix: rows are the
datasets actually consumed, columns the model families; each filled cell
names the evaluation and the outcome. Cell tint = evidence tier.

Output: output/figures/fig14_model_dataset_outcome_map.png
"""
from matplotlib.patches import FancyBboxPatch, Patch

from common import save, plt

TIER = {"primary": ("#e3eefb", "#2a78d6"), "control": ("#fff3d6", "#eda100"),
        "interp": ("#e0f5ec", "#1baf7a"), "legacy": ("#f1f0ec", "#9a9892")}

datasets = [
    ("D1  Masked crops v2 (PRIMARY)", "256 px native, neighbours zeroed\n1,054 cells · canonical 5-fold"),
    ("D2  Control crops", "unmasked / soft mask, 256 px\nsame cells and folds as D1"),
    ("D3  Legacy crops v1", "128→64 px, unmasked\nsame canonical folds as D1"),
    ("D4  Feature table", "65 features (13 selected)\n1,055 cells, field-grouped"),
    ("D5  Skeleton graphs", "1,018 cells, PyG\nfield-grouped hold-out"),
    ("D6  Nucleus-anchored crops", "112 px, unmasked, single\n811/243 field split (2026-06)"),
]
models = ["ViT-B/16\nfull fine-tune", "ResNet18\ntransfer", "Vision-Mamba\nfrom scratch",
          "Small CNN\nprobe", "RF / MLP\n(+ SHAP)", "GAT / GCN /\nGraphSAGE", "Late fusion\nViT+RF+MLP"]

cells = {
    (0, 0): ("OOF 0.629 [0.586, 0.675]\nSA-β-gal F1 0.92\nQC-passed subset: 0.622", "primary"),
    (0, 1): ("OOF 0.624 [0.579, 0.667]\nSA-β-gal F1 0.93\n= ViT (McNemar p 0.79)", "primary"),
    (0, 2): ("OOF 0.559 [0.512, 0.608]\nSA-β-gal F1 0.90\n< ViT, ResNet (p < 10⁻⁴)", "primary"),
    (0, 3): ("hard-mask row of the\ncropping ablation (0.539);\nchannel ablation: mito-only\nbgal F1 0.73 vs DIC-only 0.34", "control"),
    (1, 0): ("unmasked 0.685 [0.636, 0.734]\nbgal F1 0.985 → leakage ≈ 5.6 pts\nsoft mask 0.675", "control"),
    (1, 3): ("unmasked 0.576 · soft 0.556\nmask-as-4th-channel 0.503\n(monotonic with masking)", "control"),
    (2, 0): ("OOF 0.668 [0.619, 0.715]\nbgal F1 0.965", "legacy"),
    (2, 1): ("OOF 0.591", "legacy"),
    (2, 2): ("OOF 0.600 [0.550, 0.650]\nbgal F1 0.937", "legacy"),
    (2, 3): ("legacy row of the\ncropping ablation (0.570)", "legacy"),
    (3, 4): ("tuned RF 0.613 (hold-out)\nRF all-feature OOF 0.53–0.54\nsenescence score AUC 0.805\nSHAP: topology/spatial top", "interp"),
    (3, 6): ("feature arm of the fusion\n(30% RF + 15% MLP)", "legacy"),
    (4, 4): ("tabular graph RF 0.424\n(graph-only baseline)", "interp"),
    (4, 5): ("GAT 0.479 / 3-class 0.584\n> GCN 0.450, SAGE 0.458\n> tabular 0.424", "interp"),
    (5, 0): ("0.708 (single hold-out)\nunmasked + fold-0 optimism", "legacy"),
    (5, 2): ("0.650 (single hold-out)", "legacy"),
    (5, 3): ("compact CNN 0.575–0.66\n(single hold-out)", "legacy"),
    (5, 6): ("0.728 / 3-class 0.782\nbgal F1 0.97 · superseded;\nre-run under v2 pending", "legacy"),
}

nr, nc = len(datasets), len(models)
cw, ch = 2.85, 1.6
fig, ax = plt.subplots(figsize=(1.9 + nc * cw * 0.62, 1.2 + nr * ch * 0.62))
W, H = nc * cw, nr * ch
ax.set_xlim(-5.2, W + 0.2); ax.set_ylim(-0.2, H + 1.6); ax.axis("off")
for j, m in enumerate(models):
    ax.text(j * cw + cw / 2, H + 0.25, m, ha="center", va="bottom", fontsize=7.2,
            fontweight="bold", color="#0b0b0b")
for i, (t, s) in enumerate(datasets):
    y = H - (i + 1) * ch
    ax.text(-5.0, y + ch * 0.66, t, ha="left", va="center", fontsize=7.0,
            fontweight="bold", color="#0b0b0b")
    ax.text(-5.0, y + ch * 0.3, s, ha="left", va="center", fontsize=5.9,
            color="#52514e", linespacing=1.25)
    ax.plot([-5.2, W], [y, y], color="#e6e5e1", lw=0.6, zorder=0)
for (i, j), (txt, tier) in cells.items():
    fc, ec = TIER[tier]
    x, y = j * cw + 0.08, H - (i + 1) * ch + 0.08
    ax.add_patch(FancyBboxPatch((x, y), cw - 0.16, ch - 0.16, boxstyle="round,pad=0.03",
                                fc=fc, ec=ec, lw=1.0))
    ax.text(x + (cw - 0.16) / 2, y + (ch - 0.16) / 2, txt, ha="center", va="center",
            fontsize=5.6, color="#0b0b0b", linespacing=1.25)
handles = [Patch(fc=TIER[k][0], ec=TIER[k][1], label=l) for k, l in
           [("primary", "primary benchmark (paper headline)"),
            ("control", "controls that qualify the headline"),
            ("interp", "interpretable / graph evidence (biology rests here)"),
            ("legacy", "legacy or superseded (supplement, provenance only)")]]
ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, -0.1), ncol=2,
          frameon=False, fontsize=6.3)
ax.text(W / 2, H + 1.25, "Which model consumed which dataset, and what it showed "
        "(n = 1 biological replicate throughout)", ha="center", fontsize=9,
        fontweight="bold")
save(fig, "fig14_model_dataset_outcome_map.png")
