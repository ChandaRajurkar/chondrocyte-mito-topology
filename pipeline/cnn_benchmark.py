"""
(2) Deep-learning benchmark: a CNN on single-cell image crops + Grad-CAM.

Complements the interpretable feature model with an end-to-end CNN that
sees the raw pixels (3 channels: mito / nucleus / DIC). Grad-CAM shows
WHERE the network looks, closing the "is it learning artifacts?" question.

Run after run_pipeline:
    python -m pipeline.cnn_benchmark              # extract crops -> train -> grad-cam
    python -m pipeline.cnn_benchmark --epochs 30
    python -m pipeline.cnn_benchmark --extract-only

KEY HONESTY POINTS
  * Train/test split is by FIELD (no field shared) so the CNN cannot
    memorise an image. With n=1 this is still cell-level, NOT biological
    generalisation -- same caveat as the rest of the pipeline.
  * CPU-friendly small CNN; this is a BENCHMARK, not the headline model.

Outputs (output/cnn/):
    crops/                       per-cell 3-channel .npy crops (cached)
    crop_manifest.csv            condition/field/cell_id/path
    cnn_report.txt               held-out accuracy + confusion + caveat
    cnn_confusion.png
    gradcam_<condition>.png      Grad-CAM overlays on example cells
"""
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import measure, transform

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C
from . import io_utils, segmentation

warnings.filterwarnings("ignore")
torch.manual_seed(0)
np.random.seed(0)

OUT = C.OUTPUT / "cnn"
CROP_DIR = OUT / "crops"
MANIFEST = OUT / "crop_manifest.csv"
WINDOW = 128          # fixed pixel window (preserves cell scale)
SIZE = 64             # resized network input
CLASSES = C.CONDITIONS


# ----------------------------------------------------------------------
def extract_crops():
    """Segment each field, save a fixed-window 3-channel crop per cell."""
    CROP_DIR.mkdir(parents=True, exist_ok=True)
    rows, half = [], WINDOW // 2
    for cond in C.CONDITIONS:
        for fname, fdir in io_utils.list_fields(cond):
            ch = io_utils.load_field(fname, fdir)
            if ch is None:
                continue
            seg = segmentation.segment_field(ch)
            H, Wd = ch["shape"]
            mito = ch["mito"] / 255.0
            nuc = ch["nuc"] / 255.0
            dic = ch["dic"] / 255.0
            for r in measure.regionprops(seg["cell"]):
                if r.label == 0:
                    continue
                cy, cx = map(int, r.centroid)
                y0, y1 = cy - half, cy + half
                x0, x1 = cx - half, cx + half
                if y0 < 0 or x0 < 0 or y1 > H or x1 > Wd:
                    # pad by clamping
                    yy0, yy1 = max(0, y0), min(H, y1)
                    xx0, xx1 = max(0, x0), min(Wd, x1)
                    crop = np.zeros((WINDOW, WINDOW, 3), np.float32)
                    sub = np.stack([mito[yy0:yy1, xx0:xx1],
                                    nuc[yy0:yy1, xx0:xx1],
                                    dic[yy0:yy1, xx0:xx1]], -1)
                    crop[yy0 - y0:yy0 - y0 + sub.shape[0],
                         xx0 - x0:xx0 - x0 + sub.shape[1]] = sub
                else:
                    crop = np.stack([mito[y0:y1, x0:x1],
                                     nuc[y0:y1, x0:x1],
                                     dic[y0:y1, x0:x1]], -1).astype(np.float32)
                crop = transform.resize(crop, (SIZE, SIZE), preserve_range=True).astype(np.float32)
                rel = f"{cond}__{fname}__{r.label}.npy"
                np.save(CROP_DIR / rel, crop)
                rows.append({"condition": cond, "field": fname,
                             "cell_id": r.label, "path": rel})
        print(f"  {cond}: cumulative {len(rows)} crops")
    man = pd.DataFrame(rows)
    man.to_csv(MANIFEST, index=False)
    print(f"[crops] {len(man)} crops -> {MANIFEST}")
    return man


# ----------------------------------------------------------------------
class SmallCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),  # last conv -> grad-cam
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.3), nn.Linear(64, n_classes))

    def forward(self, x):
        f = self.features(x)
        return self.head(f)


class CropDS(torch.utils.data.Dataset):
    def __init__(self, man, augment=False):
        self.man = man.reset_index(drop=True)
        self.augment = augment

    def __len__(self):
        return len(self.man)

    def __getitem__(self, i):
        r = self.man.iloc[i]
        x = np.load(CROP_DIR / r["path"]).transpose(2, 0, 1).astype(np.float32)
        if self.augment:
            if np.random.rand() < 0.5:
                x = x[:, :, ::-1].copy()
            if np.random.rand() < 0.5:
                x = x[:, ::-1, :].copy()
            x = np.rot90(x, np.random.randint(4), axes=(1, 2)).copy()
        y = CLASSES.index(r["condition"])
        return torch.from_numpy(x), y


def _split_by_field(man, frac=0.25):
    """Hold out whole fields (no leakage between train/test)."""
    rng = np.random.default_rng(0)
    test_idx = []
    for cond in C.CONDITIONS:
        fields = man[man.condition == cond]["field"].unique()
        rng.shuffle(fields)
        k = max(1, int(len(fields) * frac))
        test_idx.append(set(fields[:k]))
    test_fields = set().union(*test_idx)
    te = man[man.field.isin(test_fields)]
    tr = man[~man.field.isin(test_fields)]
    return tr, te


def train(epochs=25):
    man = pd.read_csv(MANIFEST)
    tr, te = _split_by_field(man)
    dl_tr = torch.utils.data.DataLoader(CropDS(tr, augment=True), batch_size=32, shuffle=True)
    dl_te = torch.utils.data.DataLoader(CropDS(te), batch_size=64)

    # class weights for imbalance
    counts = tr["condition"].value_counts().reindex(CLASSES).fillna(0).values
    w = torch.tensor((counts.sum() / (counts + 1)).astype(np.float32))
    model = SmallCNN(len(CLASSES))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss(weight=w)

    for ep in range(epochs):
        model.train()
        tot = 0.0
        for xb, yb in dl_tr:
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward(); opt.step()
            tot += loss.item() * len(xb)
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  epoch {ep+1:2d}/{epochs}  train_loss={tot/len(tr):.3f}")

    # evaluate
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for xb, yb in dl_te:
            ps.append(model(xb).argmax(1).numpy()); ys.append(yb.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    acc = accuracy_score(y, p)
    rep = classification_report(y, p, labels=range(len(CLASSES)),
                                target_names=CLASSES, zero_division=0)
    caveat = (f"\nHeld-out (field-grouped) accuracy: {acc:.3f}  "
              f"(chance={1/len(CLASSES):.2f})\n"
              f"Train cells={len(tr)}  Test cells={len(te)} from held-out fields.\n"
              "*** n=1 biological replicate: this is cell-level generalisation\n"
              "across fields, NOT across biological samples. ***\n")
    (OUT / "cnn_report.txt").write_text(rep + caveat, encoding="utf-8")
    print(rep); print(caveat)

    cm = confusion_matrix(y, p, labels=range(len(CLASSES)), normalize="true")
    plt.figure(figsize=(5.5, 5))
    plt.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    plt.xticks(range(5), CLASSES, rotation=45); plt.yticks(range(5), CLASSES)
    for i in range(5):
        for j in range(5):
            plt.text(j, i, f"{cm[i,j]:.2f}", ha="center", va="center",
                     color="white" if cm[i, j] > .5 else "black")
    plt.ylabel("True"); plt.xlabel("Predicted")
    plt.title(f"CNN benchmark (field-grouped)  acc={acc:.2f}")
    plt.colorbar(fraction=0.046); plt.tight_layout()
    plt.savefig(OUT / "cnn_confusion.png", dpi=150); plt.close()

    torch.save(model.state_dict(), OUT / "cnn_model.pt")
    grad_cam(model, te)
    return acc


# ----------------------------------------------------------------------
def grad_cam(model, te):
    """Grad-CAM on one example cell per condition."""
    model.eval()
    target_layer = model.features[-1]
    acts, grads = {}, {}

    def fwd_hook(m, i, o): acts["v"] = o.detach()
    def bwd_hook(m, gi, go): grads["v"] = go[0].detach()
    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    fig, axes = plt.subplots(2, len(C.CONDITIONS), figsize=(3 * len(C.CONDITIONS), 6))
    for j, cond in enumerate(C.CONDITIONS):
        sub = te[te.condition == cond]
        if len(sub) == 0:
            continue
        r = sub.iloc[len(sub) // 2]
        x = np.load(CROP_DIR / r["path"]).transpose(2, 0, 1).astype(np.float32)
        xt = torch.from_numpy(x[None]).requires_grad_(True)
        out = model(xt)
        cls = out.argmax(1).item()
        model.zero_grad(); out[0, cls].backward()
        a, g = acts["v"][0], grads["v"][0]
        weights = g.mean(dim=(1, 2))
        cam = F.relu((weights[:, None, None] * a).sum(0)).numpy()
        cam = transform.resize(cam, (SIZE, SIZE), preserve_range=True)
        cam = (cam - cam.min()) / (np.ptp(cam) + 1e-8)

        rgb = np.stack([x[0], x[2], x[1]], -1)        # mito,DIC,nuc -> R,G,B-ish display
        rgb = (rgb - rgb.min()) / (np.ptp(rgb) + 1e-8)
        axes[0, j].imshow(rgb); axes[0, j].set_title(f"{cond}\npred={CLASSES[cls]}", fontsize=9)
        axes[1, j].imshow(rgb); axes[1, j].imshow(cam, cmap="jet", alpha=0.45)
        for ax in (axes[0, j], axes[1, j]):
            ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].set_ylabel("input", fontsize=10)
    axes[1, 0].set_ylabel("Grad-CAM", fontsize=10)
    fig.suptitle("CNN Grad-CAM: where the network looks (red=mito, blue=nucleus)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "gradcam_all.png", dpi=160); plt.close(fig)
    h1.remove(); h2.remove()
    print(f"[grad-cam] saved {OUT/'gradcam_all.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--extract-only", action="store_true")
    ap.add_argument("--no-extract", action="store_true",
                    help="reuse cached crops")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.no_extract and not MANIFEST.exists():
        extract_crops()
    elif not args.no_extract and not args.extract_only:
        extract_crops()
    if args.extract_only:
        return
    train(epochs=args.epochs)
    print(f"\nAll CNN outputs in {OUT}")


if __name__ == "__main__":
    main()
