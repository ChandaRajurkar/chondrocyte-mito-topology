"""Figure S6: out-of-fold confusion matrices for every GPU run.
Output: output/figures/figS6_oof_confusion_matrices.png"""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

from common import CONDS, GPU, LABELS, save, plt

runs = [("vit_v2", "vit", "ViT-B/16, masked (primary)"),
        ("resnet18_v2", "resnet18", "ResNet18, masked (primary)"),
        ("mamba_v2", "mamba", "Vision-Mamba, masked (primary)"),
        ("vit_unmasked", "vit", "ViT-B/16, unmasked (leakage control)"),
        ("vit_softmask", "vit", "ViT-B/16, soft mask (control)"),
        ("vit_v2_qc", "vit", "ViT-B/16, masked, QC-passed (n = 1,003)")]
fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.2), gridspec_kw=dict(wspace=0.35, hspace=0.5))
for ax, (tag, m, title) in zip(axes.ravel(), runs):
    z = np.load(GPU / tag / f"{m}_predictions.npz", allow_pickle=True)
    y, p = z["true5"], z["pred5"]
    cm = confusion_matrix(y, p, labels=range(5), normalize="true")
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if cm[i, j] > 0.55 else "#0b0b0b")
    ax.set_xticks(range(5), [LABELS[c] for c in CONDS], fontsize=6, rotation=35, ha="right")
    ax.set_yticks(range(5), [LABELS[c] for c in CONDS], fontsize=6)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"{title}\nOOF accuracy {accuracy_score(y, p):.3f}", fontsize=7, loc="left")
axes[1, 0].set_ylabel("true"); axes[1, 0].set_xlabel("predicted")
save(fig, "figS6_oof_confusion_matrices.png")
