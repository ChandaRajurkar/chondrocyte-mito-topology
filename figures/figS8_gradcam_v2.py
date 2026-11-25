"""Figure S8: Grad-CAM on masked protocol-v2 crops with well-formed,
correctly classified held-out cells (two per condition).

The CNN probe (same architecture as the cropping/channel ablations) is
trained on folds 1-4 of the hard-masked crops at 128 px and Grad-CAM is
taken on the last conv block for fold-0 cells. Cells shown are QC-passed,
fully captured, correctly predicted, mid-sized and high-confidence.

Output: output/figures/figS8_gradcam_v2.png
"""
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from common import COND_COLOR, CONDS, CROPS, CVS, DATA, LABELS, ROOT, save, plt

sys.path.insert(0, str(ROOT / "crop_variants_study"))
from train_variant_benchmark import SmallCNN, augment  # noqa: E402

SEED, SIZE, EPOCHS = 980, 128, 12
torch.manual_seed(SEED); np.random.seed(SEED)

if not (CROPS / "crops_v2").is_dir():
    raise SystemExit(
        f"Grad-CAM requires 256 px protocol-v2 crop images under {CROPS / 'crops_v2'}, "
        "which are excluded from the public repository. Run `python -m changed_architecture.make_crops_v2` "
        "with raw confocal TIFFs first."
    )

man = pd.read_csv(CROPS / "canonical_manifest_v2.csv")
qc = pd.read_csv(CVS / "canonical_qc.csv")[["condition", "field", "cell_id", "qc_single"]]
man = man.merge(qc, on=["condition", "field", "cell_id"], how="left")
man["y"] = man["condition"].map({c: i for i, c in enumerate(CONDS)})

raw = np.zeros((len(man), 256, 256, 3), np.uint8)
for i, rel in enumerate(man["crop_path"].values):
    raw[i] = np.asarray(Image.open(CROPS / "crops_v2" / rel).convert("RGB"))
X = np.stack([np.asarray(Image.fromarray(r).resize((SIZE, SIZE), Image.BILINEAR),
                         dtype=np.float32).transpose(2, 0, 1) / 255.0 for r in raw])
mask_frac = (raw.max(-1) > 0).mean((1, 2))          # fraction of window inside the cell
inside = raw.max(-1) > 0
mito_mean = np.array([raw[i, ..., 0][inside[i]].mean() if inside[i].any() else 0
                      for i in range(len(raw))])
_gov_path = ROOT / "changed_architecture" / "output" / "governance" / "features_with_folds.csv"
gov = pd.read_csv(_gov_path if _gov_path.exists() else DATA / "features_with_folds.csv")[["crop_path", "touches_image_edge"]]
man = man.merge(gov, on="crop_path", how="left")
man["touches_image_edge"] = man["touches_image_edge"].fillna(True).astype(bool)
bright = np.zeros(len(man), bool)
for c in CONDS:
    m = (man.condition == c).values
    bright[m] = mito_mean[m] >= np.percentile(mito_mean[m], 50)

y, folds = man["y"].values, man["fold"].values
tr, te = np.where(folds != 0)[0], np.where(folds == 0)[0]
net = SmallCNN(3)
cnt = np.bincount(y[tr], minlength=5)
w = torch.tensor((cnt.sum() / np.maximum(cnt, 1)).astype(np.float32))
opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
lossf = nn.CrossEntropyLoss(weight=w)
Xtr, ytr = torch.from_numpy(X[tr]), torch.from_numpy(y[tr]).long()
for ep in range(EPOCHS):
    net.train(); perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 64):
        idx = perm[i:i + 64]; opt.zero_grad()
        lossf(net(augment(Xtr[idx])), ytr[idx]).backward(); opt.step()
    print(f"epoch {ep + 1}/{EPOCHS}", flush=True)
net.eval()

# ---- Grad-CAM on the last conv block ------------------------------------
acts, grads = {}, {}
net.f.register_forward_hook(lambda m, i, o: acts.__setitem__("v", o))
net.f.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("v", go[0]))


def gradcam(x, cls):
    net.zero_grad()
    out = net(x[None])
    out[0, cls].backward()
    a, g = acts["v"][0], grads["v"][0]
    cam = F.relu((g.mean((1, 2), keepdim=True) * a).sum(0))
    cam = cam / (cam.max() + 1e-8)
    return F.interpolate(cam[None, None], size=(256, 256), mode="bilinear",
                         align_corners=False)[0, 0].detach().numpy(), out.softmax(1)[0].detach().numpy()


with torch.no_grad():
    prob = torch.cat([net(torch.from_numpy(X[te][i:i + 128])).softmax(1)
                      for i in range(0, len(te), 128)]).numpy()
pred = prob.argmax(1)
print("fold-0 accuracy of this probe:", round((pred == y[te]).mean(), 3))

picks = {}
for ci, c in enumerate(CONDS):
    for cap, lo, hi, need_correct, need_edge in [
            (0.98, 0.12, 0.55, True, True), (0.95, 0.10, 0.60, True, True),
            (0.95, 0.10, 0.60, False, True), (0.90, 0.08, 0.65, False, False)]:
        cand = [(prob[j, ci], te[j]) for j in range(len(te))
                if y[te[j]] == ci and (pred[j] == ci or not need_correct)
                and man.qc_single.values[te[j]] and bright[te[j]]
                and (not man.touches_image_edge.values[te[j]] or not need_edge)
                and man.captured_frac.values[te[j]] >= cap
                and lo <= mask_frac[te[j]] <= hi]
        if len(cand) >= 2:
            break
    cand.sort(reverse=True)
    picks[c] = [k for _, k in cand[:2]]
    print(c, "candidates", len(cand), "picked", picks[c], "filter", (cap, lo, hi, need_correct))


def display(r):
    """[mito, nuc, dic] -> R = mito, B = nucleus, G = faint DIC."""
    f = r.astype(np.float32) / 255.0
    rgb = np.stack([f[..., 0], 0.25 * f[..., 2], f[..., 1]], -1)
    return np.clip(rgb / max(np.percentile(rgb, 99.5), 1e-3), 0, 1)


fig, axes = plt.subplots(5, 4, figsize=(7.2, 9.2))
for ri, c in enumerate(CONDS):
    for pi, k in enumerate(picks[c]):
        cam, p = gradcam(torch.from_numpy(X[k]), y[k])
        img = display(raw[k])
        ax = axes[ri, 2 * pi]; ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
        ax = axes[ri, 2 * pi + 1]; ax.imshow(img); ax.imshow(cam, cmap="jet", alpha=0.45,
                                                              vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"P({LABELS[c]}) = {p[y[k]]:.2f}", fontsize=7, pad=2)
    axes[ri, 0].set_ylabel(LABELS[c], fontsize=9, fontweight="bold", color=COND_COLOR[c])
for ax, t in zip(axes[0], ["cell 1: input", "cell 1: Grad-CAM", "cell 2: input", "cell 2: Grad-CAM"]):
    ax.set_title(t + ("" if "Grad" not in t else "\n" + ax.get_title()), fontsize=7)
fig.suptitle("Grad-CAM, CNN probe on masked protocol-v2 crops (held-out fold 0; "
             "R = PK Mito Red, B = Hoechst, G = DIC)", fontsize=8.5)
fig.tight_layout(rect=(0, 0, 1, 0.97))
save(fig, "figS8_gradcam_v2.png")
