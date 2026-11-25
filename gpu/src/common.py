"""
Shared data loading, augmentation, and reporting for every GPU model.

CRITICAL: every training script in this package must load folds from
canonical_manifest.csv (built from the CPU run's
governance/canonical_splits.csv), NOT re-split randomly. That is what makes
these GPU results comparable to the CPU leaderboord (RF, small CNN,
ResNet18-CPU, ViT linear probe) — same held-out cells, same held-out fields.
"""
import numpy as np
import pandas as pd
from PIL import Image

from . import config as C


def load_manifest():
    print(f"crop protocol: {C.CROP_PROTOCOL} ({C.MANIFEST.name}, "
          f"{C.CROP_SIZE}px native) | QC filter: {C.QC_FILTER}")
    df = pd.read_csv(C.MANIFEST)
    if C.QC_FILTER:
        qc = pd.read_csv(C.QC_FILE)
        keep = qc[qc["qc_single"]][["condition", "field", "cell_id"]]
        df = df.merge(keep, on=["condition", "field", "cell_id"], how="inner")
        print(f"QC filter kept {len(df)} cells")
    assert set(df["fold"].unique()) <= set(range(C.N_FOLDS))
    # leakage guard: a field must never span two folds
    per_field = df.groupby("field")["fold"].nunique()
    assert (per_field == 1).all(), "canonical_manifest.csv: a field spans folds!"
    df["y"] = df["condition"].map({c: i for i, c in enumerate(C.CONDITIONS)})
    df["grp"] = df["condition"].map(C.CONDITION_GROUP).map(
        {g: i for i, g in enumerate(C.GROUPS)})
    return df.reset_index(drop=True)


def load_crops(df):
    """(N,3,S,S) float32 in 0..1 at native protocol resolution, row order = df."""
    X = np.zeros((len(df), 3, C.CROP_SIZE, C.CROP_SIZE), np.float32)
    for i, rel in enumerate(df["crop_path"].values):
        X[i] = (np.asarray(Image.open(C.CROP_DIR / rel), dtype=np.float32)
                .transpose(2, 0, 1) / 255.0)
    return X


def to_input_size(x, size):
    """Resize a (B,3,S,S) batch to the model's input size. Under protocol v2
    this is always a DOWNSAMPLE from 256 native; the v1 chain's destructive
    store-at-64-then-upsample is gone."""
    import torch.nn.functional as F
    if x.shape[-1] == size:
        return x
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def fold_split(df, holdout=None):
    """Boolean (train_mask, test_mask) for the canonical hold-out fold."""
    k = C.HOLDOUT_FOLD if holdout is None else holdout
    test = (df["fold"].values == k)
    return ~test, test


def class_weights(y, n_classes):
    cnt = np.bincount(y, minlength=n_classes)
    w = cnt.sum() / np.maximum(cnt, 1)
    return (w / w.mean()).astype(np.float32)


def report(y_true, y_pred, labels, name=""):
    from sklearn.metrics import accuracy_score, f1_score, classification_report
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    rep = classification_report(y_true, y_pred, labels=range(len(labels)),
                                target_names=labels, zero_division=0)
    return acc, f1, rep


def save_confusion(y_true, y_pred, labels, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)), normalize="true")
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    im = ax.imshow(cm, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45)
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > 0.5 else "black")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def augment(x):
    """Flips + 90-degree rotations (cells have no canonical orientation)."""
    if np.random.rand() < 0.5:
        x = torch_flip(x, 3)
    if np.random.rand() < 0.5:
        x = torch_flip(x, 2)
    import torch
    return torch.rot90(x, int(np.random.randint(4)), [2, 3])


def torch_flip(x, dim):
    import torch
    return torch.flip(x, [dim])
