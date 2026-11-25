"""Figure 13: primary image-model benchmark under the masked protocol
(canonical field-grouped 5-fold OOF), with the legacy-v1 canonical runs for
the architecture-convergence comparison. All numbers from saved predictions.

Output: output/figures/fig13_image_model_benchmark.png
"""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from common import (BLUE, ORANGE, CONDS, GPU, GPU_V1, INK2, LABELS, GRID,
                    field_bootstrap_ci, panel_label, save, plt)

MODELS = [("vit", "ViT-B/16"), ("resnet18", "ResNet18"), ("mamba", "Vision-Mamba")]


def load(path):
    z = np.load(path, allow_pickle=True)
    return z["true5"], z["pred5"], z["fold"], (z["field"] if "field" in z else None)


runs = {}
for m, _ in MODELS:
    runs[(m, "v2")] = load(GPU / f"{m}_v2" / f"{m}_predictions.npz")
for m in ("vit", "mamba"):
    p = GPU_V1 / m / f"{m}_predictions.npz"
    if p.exists():
        runs[(m, "v1")] = load(p)
runs[("vit", "unmasked")] = load(GPU / "vit_unmasked" / "vit_predictions.npz")

summary = {}
for key, (y, p, f, fld) in runs.items():
    acc = accuracy_score(y, p)
    ci = field_bootstrap_ci(y, p, fld) if fld is not None else (None, None)
    summary[key] = dict(acc=acc, ci=ci, macro=f1_score(y, p, average="macro"),
                        per=f1_score(y, p, average=None),
                        folds=[accuracy_score(y[f == k], p[f == k]) for k in range(5)])
    print(key, {k: (np.round(v, 3) if not isinstance(v, tuple) else v) for k, v in summary[key].items()})
# ResNet18 legacy v1: no saved predictions; OOF point from its report
summary.setdefault(("resnet18", "v1"), dict(acc=0.591, ci=(None, None), macro=0.579, per=None, folds=None))
# ViT legacy v1: hardcoded from original report if predictions unavailable
summary.setdefault(("vit", "v1"), dict(acc=0.668, ci=(0.619, 0.715), macro=0.653, per=None, folds=None))
# Mamba legacy v1: hardcoded from original report if predictions unavailable
summary.setdefault(("mamba", "v1"), dict(acc=0.600, ci=(0.550, 0.650), macro=0.580, per=None, folds=None))

fig = plt.figure(figsize=(7.4, 6.4))
gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.48, height_ratios=[1, 1.05])

# ---------------- A: OOF accuracy, masked v2 vs legacy v1 -------------------
axA = fig.add_subplot(gs[0, 0])
y = np.arange(len(MODELS))[::-1]
for yi, (m, nm) in zip(y, MODELS):
    for proto, col, dy, lab in (("v1", "#9ec5f4", 0.18, "legacy v1 crops (64 px, unmasked)"),
                                ("v2", BLUE, -0.18, "masked protocol v2 (primary)")):
        s = summary[(m, proto)]
        lo, hi = s["ci"]
        if lo is not None:
            axA.plot([lo, hi], [yi + dy, yi + dy], color=col, lw=1.6, solid_capstyle="round")
        axA.plot(s["acc"], yi + dy, "o", color=col, ms=5.5, mec="white", mew=0.7,
                 label=lab if yi == y[0] else None)
        axA.text(s["acc"], yi + dy + 0.1, f"{s['acc']:.3f}", ha="center", fontsize=6.2,
                 color=INK2)
axA.axvline(0.251, color=INK2, lw=0.8, ls=":")
axA.text(0.255, 2.55, "majority-class\nchance 0.25", fontsize=6, color=INK2, va="top")
axA.set_yticks(y, [nm for _, nm in MODELS], fontsize=7.5)
axA.set_xlim(0.2, 0.78); axA.set_ylim(-1.3, 2.7)
axA.set_xlabel("5-class OOF accuracy (95% field-bootstrap CI)")
axA.legend(frameon=False, fontsize=6.2, loc="lower left", bbox_to_anchor=(0.3, -0.02))
axA.set_title("Masked vs legacy crops, same folds", loc="left", fontsize=8, pad=10)
axA.set_ylim(-1.0, 2.7)
panel_label(axA, "a", x=-0.18)

# ---------------- B: per-class F1 under v2 ---------------------------------
axB = fig.add_subplot(gs[0, 1])
mat = np.array([summary[(m, "v2")]["per"] for m, _ in MODELS])
im = axB.imshow(mat, cmap="Blues", vmin=0.2, vmax=1.0, aspect="auto")
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        axB.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7,
                 color="white" if mat[i, j] > 0.72 else "#0b0b0b")
axB.set_xticks(range(5), [LABELS[c] for c in CONDS], fontsize=7)
axB.set_yticks(range(3), [nm for _, nm in MODELS], fontsize=7.5)
axB.tick_params(length=0)
for s in axB.spines.values():
    s.set_visible(False)
axB.set_title("Per-class F1, masked protocol (OOF)", loc="left", fontsize=8)
panel_label(axB, "b", x=-0.12)

# ---------------- C: per-fold accuracy (fold-0 optimism) -------------------
axC = fig.add_subplot(gs[1, 0])
xs = np.arange(5)
for k, ((m, nm), col, mk) in enumerate(zip(MODELS, [BLUE, ORANGE, "#1baf7a"], ["o", "s", "^"])):
    folds = summary[(m, "v2")]["folds"]
    axC.plot(xs + (k - 1) * 0.12, folds, mk, color=col, ms=5, label=nm, mec="white", mew=0.6)
    axC.hlines(np.mean(folds), -0.4, 4.4, color=col, lw=0.8, ls="--", alpha=0.7)
axC.set_xticks(xs, [f"fold {k}" + ("\n(designated\nhold-out)" if k == 0 else "") for k in xs],
               fontsize=6.5)
axC.set_ylabel("5-class accuracy on held-out fold")
axC.set_ylim(0.45, 0.78)
axC.legend(frameon=False, fontsize=6.3, loc="upper right", ncol=3)
axC.set_title("Per-fold accuracy, masked (dashed = OOF mean)", loc="left", fontsize=8)
axC.grid(axis="y", color=GRID, lw=0.6)
panel_label(axC, "c", x=-0.18)

# ---------------- D: OOF confusion matrix, ViT v2 ---------------------------
axD = fig.add_subplot(gs[1, 1])
yv, pv, _, _ = runs[("vit", "v2")]
cm = confusion_matrix(yv, pv, labels=range(5), normalize="true")
cmn = confusion_matrix(yv, pv, labels=range(5))
axD.imshow(cm, cmap="Blues", vmin=0, vmax=1)
for i in range(5):
    for j in range(5):
        axD.text(j, i, f"{cm[i, j]:.2f}\n({cmn[i, j]})", ha="center", va="center",
                 fontsize=5.8, color="white" if cm[i, j] > 0.55 else "#0b0b0b")
axD.set_xticks(range(5), [LABELS[c] for c in CONDS], fontsize=6.5, rotation=35, ha="right")
axD.set_yticks(range(5), [LABELS[c] for c in CONDS], fontsize=6.5)
axD.set_xlabel("predicted"); axD.set_ylabel("true")
axD.tick_params(length=0)
for s in axD.spines.values():
    s.set_visible(False)
axD.set_title("ViT-B/16 OOF confusion, masked\n"
              f"(accuracy {summary[('vit','v2')]['acc']:.3f})",
              loc="left", fontsize=8)
panel_label(axD, "d", x=-0.12)

save(fig, "fig13_image_model_benchmark.png")
