"""
(2b) Stronger deep-learning model: ResNet18 (transfer learning).

This upgrades the small from-scratch CNN (cnn_benchmark.py) to a deeper
residual network. When run with internet it loads ImageNet-pretrained
weights and fine-tunes (transfer learning) -- the recommended setup for
limited data. Offline it falls back to training from scratch and says so.

Reuses the cached crops from cnn_benchmark (run that first, or this will
extract them):
    python -m pipeline.cnn_benchmark --extract-only     # if crops not cached
    python -m pipeline.deep_model                       # auto pretrained-if-online
    python -m pipeline.deep_model --scratch --epochs 20 # force from-scratch

Outputs (output/deep/):
    deep_report.txt        held-out accuracy + confusion + caveat
    deep_confusion.png
    deep_gradcam.png       Grad-CAM (ResNet layer4) on example cells
    deep_model.pt
"""
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import transform

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from . import config as C
from .cnn_benchmark import (CropDS, _split_by_field, CROP_DIR, MANIFEST,
                            CLASSES, extract_crops, SIZE)

warnings.filterwarnings("ignore")
torch.manual_seed(0); np.random.seed(0)
OUT = C.OUTPUT / "deep"


def build_resnet(pretrained):
    weights = None
    mode = "from-scratch"
    if pretrained:
        try:
            weights = tvm.ResNet18_Weights.IMAGENET1K_V1
            net = tvm.resnet18(weights=weights)
            mode = "ImageNet-pretrained (transfer learning)"
        except Exception as e:
            print(f"[deep] pretrained weights unavailable ({type(e).__name__}); "
                  f"training from scratch")
            net = tvm.resnet18(weights=None)
    else:
        net = tvm.resnet18(weights=None)
    net.fc = nn.Linear(net.fc.in_features, len(CLASSES))
    return net, mode


def train(epochs=20, pretrained=True):
    OUT.mkdir(parents=True, exist_ok=True)
    if not MANIFEST.exists():
        extract_crops()
    man = pd.read_csv(MANIFEST)
    tr, te = _split_by_field(man)
    dl_tr = torch.utils.data.DataLoader(CropDS(tr, augment=True), batch_size=32, shuffle=True)
    dl_te = torch.utils.data.DataLoader(CropDS(te), batch_size=64)

    net, mode = build_resnet(pretrained)
    print(f"[deep] ResNet18 — {mode}")
    counts = tr["condition"].value_counts().reindex(CLASSES).fillna(0).values
    w = torch.tensor((counts.sum() / (counts + 1)).astype(np.float32))
    opt = torch.optim.Adam(net.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.CrossEntropyLoss(weight=w)

    for ep in range(epochs):
        net.train(); tot = 0.0
        for xb, yb in dl_tr:
            opt.zero_grad()
            loss = lossf(net(xb), yb)
            loss.backward(); opt.step()
            tot += loss.item() * len(xb)
        sched.step()
        if (ep + 1) % 4 == 0 or ep == 0:
            print(f"  epoch {ep+1:2d}/{epochs}  train_loss={tot/len(tr):.3f}")

    net.eval(); ys, ps = [], []
    with torch.no_grad():
        for xb, yb in dl_te:
            ps.append(net(xb).argmax(1).numpy()); ys.append(yb.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    acc = accuracy_score(y, p)
    rep = classification_report(y, p, labels=range(len(CLASSES)),
                                target_names=CLASSES, zero_division=0)
    caveat = (f"\nModel: ResNet18 ({mode})\n"
              f"Held-out (field-grouped) accuracy: {acc:.3f}  (chance={1/len(CLASSES):.2f})\n"
              f"Train cells={len(tr)}  Test cells={len(te)}.\n"
              "*** n=1 biological replicate: cell-level generalisation across\n"
              "fields, NOT across biological samples. For the real transfer-\n"
              "learning result, rerun online so ImageNet weights can load. ***\n")
    (OUT / "deep_report.txt").write_text(rep + caveat, encoding="utf-8")
    print(rep); print(caveat)

    cm = confusion_matrix(y, p, labels=range(len(CLASSES)), normalize="true")
    plt.figure(figsize=(5.5, 5))
    plt.imshow(cm, cmap="Greens", vmin=0, vmax=1)
    plt.xticks(range(5), CLASSES, rotation=45); plt.yticks(range(5), CLASSES)
    for i in range(5):
        for j in range(5):
            plt.text(j, i, f"{cm[i,j]:.2f}", ha="center", va="center",
                     color="white" if cm[i, j] > .5 else "black")
    plt.ylabel("True"); plt.xlabel("Predicted")
    plt.title(f"ResNet18 ({'pretrained' if 'pretrained' in mode else 'scratch'})  acc={acc:.2f}")
    plt.colorbar(fraction=0.046); plt.tight_layout()
    plt.savefig(OUT / "deep_confusion.png", dpi=150); plt.close()
    torch.save(net.state_dict(), OUT / "deep_model.pt")
    tag = "tl" if "pretrained" in mode else "scratch"
    torch.save(net.state_dict(), OUT / f"deep_model_{tag}.pt")   # tagged copy for the web app
    _gradcam(net, te)
    return acc


def _gradcam(net, te):
    net.eval()
    target = net.layer4[-1]
    acts, grads = {}, {}
    h1 = target.register_forward_hook(lambda m, i, o: acts.__setitem__("v", o.detach()))
    h2 = target.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("v", go[0].detach()))
    fig, axes = plt.subplots(2, len(C.CONDITIONS), figsize=(3 * len(C.CONDITIONS), 6))
    for j, cond in enumerate(C.CONDITIONS):
        sub = te[te.condition == cond]
        if len(sub) == 0:
            continue
        r = sub.iloc[len(sub) // 2]
        x = np.load(CROP_DIR / r["path"]).transpose(2, 0, 1).astype(np.float32)
        xt = torch.from_numpy(x[None]).requires_grad_(True)
        out = net(xt); cls = out.argmax(1).item()
        net.zero_grad(); out[0, cls].backward()
        a, g = acts["v"][0], grads["v"][0]
        cam = F.relu((g.mean((1, 2))[:, None, None] * a).sum(0)).numpy()
        cam = transform.resize(cam, (SIZE, SIZE), preserve_range=True)
        cam = (cam - cam.min()) / (np.ptp(cam) + 1e-8)
        rgb = np.stack([x[0], x[2], x[1]], -1)
        rgb = (rgb - rgb.min()) / (np.ptp(rgb) + 1e-8)
        axes[0, j].imshow(rgb); axes[0, j].set_title(f"{cond}\npred={CLASSES[cls]}", fontsize=9)
        axes[1, j].imshow(rgb); axes[1, j].imshow(cam, cmap="jet", alpha=0.45)
        for ax in (axes[0, j], axes[1, j]):
            ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].set_ylabel("input"); axes[1, 0].set_ylabel("Grad-CAM")
    fig.suptitle("ResNet18 Grad-CAM (red=mito, blue=nucleus)", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "deep_gradcam.png", dpi=160); plt.close(fig)
    h1.remove(); h2.remove()
    print(f"[grad-cam] saved {OUT/'deep_gradcam.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--scratch", action="store_true", help="force from-scratch (no pretrained)")
    args = ap.parse_args()
    train(epochs=args.epochs, pretrained=not args.scratch)
    print(f"\nAll deep-model outputs in {OUT}")


if __name__ == "__main__":
    main()
