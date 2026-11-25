"""
Stage 5b — Deep model on single-cell CROPS under the SAME canonical split.

Implements review items:
  A1 : input = image crops (not engineered features).
  A2 : train = canonical folds != HOLDOUT_FOLD, test = HOLDOUT_FOLD —
       exactly the split the feature models report on, so the leaderboard
       is like-for-like.

A compact CNN is trained on CPU. ViT-B/16 and Vision-Mamba stay in the GPU
package (gpu_mamba_package/) — when re-run they MUST consume
governance/canonical_splits.csv (this file writes the split manifest they
need as deep/crop_manifest.csv).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from . import config as C
from . import governance as G

EPOCHS = 12
BATCH = 64
LR = 1e-3


class CropDS(Dataset):
    def __init__(self, frame):
        self.paths = [str(C.CROP_DIR / p) for p in frame["crop_path"]]
        self.y = frame["y"].values

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = np.asarray(Image.open(self.paths[i]), dtype=np.float32) / 255.0
        x = torch.from_numpy(img.transpose(2, 0, 1))
        return (x - 0.5) / 0.5, int(self.y[i])


class SmallCNN(nn.Module):
    def __init__(self, n_classes=5):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1),
                                 nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 16), block(16, 32), block(32, 64))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Linear(64, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def run_deep():
    C.ensure_dirs()
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)
    df = G.load_dataset()
    df = df[(df["crop_path"].astype(str) != "") &
            df["crop_path"].notna()].reset_index(drop=True)
    df["y"] = df["condition"].map({c: i for i, c in enumerate(C.CONDITIONS)})
    df[["condition", "field", "cell_id", "fold", "crop_path"]].to_csv(
        C.DEEP_DIR / "crop_manifest.csv", index=False)

    tr = df[df["fold"] != C.HOLDOUT_FOLD]
    te = df[df["fold"] == C.HOLDOUT_FOLD]
    print(f"[deep] train {len(tr)} crops / test {len(te)} crops "
          f"(hold-out fold {C.HOLDOUT_FOLD}, field-grouped)")

    counts = tr["y"].value_counts().reindex(range(5)).fillna(0).values
    weights = torch.tensor((counts.sum() / np.maximum(counts, 1)),
                           dtype=torch.float32)
    weights = weights / weights.mean()

    model = SmallCNN()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    lossf = nn.CrossEntropyLoss(weight=weights)
    tr_dl = DataLoader(CropDS(tr), batch_size=BATCH, shuffle=True)
    te_dl = DataLoader(CropDS(te), batch_size=BATCH)

    for ep in range(EPOCHS):
        model.train()
        tot = 0.0
        for x, y in tr_dl:
            opt.zero_grad()
            loss = lossf(model(x), y)
            loss.backward()
            opt.step()
            tot += float(loss) * len(y)
        print(f"  epoch {ep + 1}/{EPOCHS} loss {tot / len(tr):.4f}")

    model.eval()
    preds = []
    with torch.no_grad():
        for x, _ in te_dl:
            preds.append(model(x).argmax(1).numpy())
    yp = np.concatenate(preds)
    yt = te["y"].values
    bgal_idx = C.CONDITIONS.index("bgal")
    res = dict(model="small_cnn_crops", n=len(te),
               holdout_accuracy=round(accuracy_score(yt, yp), 3),
               holdout_macro_f1=round(f1_score(yt, yp, average="macro"), 3),
               holdout_bgal_f1=round(f1_score(yt == bgal_idx, yp == bgal_idx), 3))
    pd.DataFrame([res]).to_csv(C.DEEP_DIR / "cnn_holdout_report.csv", index=False)
    torch.save(model.state_dict(), C.DEEP_DIR / "small_cnn.pt")

    cm = confusion_matrix(yt, yp, labels=range(5))
    fig, ax = plt.subplots(figsize=(5, 4.4))
    im = ax.imshow(cm, cmap="Purples")
    ax.set_xticks(range(5), C.CONDITIONS, rotation=45)
    ax.set_yticks(range(5), C.CONDITIONS)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title("Small CNN on crops (hold-out fold, field-grouped)")
    fig.colorbar(im, shrink=0.8)
    fig.tight_layout()
    fig.savefig(C.DEEP_DIR / "cnn_confusion.png", dpi=150)
    plt.close(fig)
    print(f"[deep] {res}")
    return res


if __name__ == "__main__":
    run_deep()
