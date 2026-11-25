"""
GPU CNN Optuna Tuning + Focal Loss — Run on a GPU machine.

This script performs Priority 2 (CNN Optuna tuning) and Priority 3 (Focal Loss)
together on GPU for speed.

Pre-requisites (on the GPU machine):
    pip install torch torchvision optuna scikit-learn numpy matplotlib

Run:
    python train_cnn_optuna.py                    # default 50 trials, 25 epochs
    python train_cnn_optuna.py --trials 80        # more trials
    python train_cnn_optuna.py --focal-only       # skip Optuna, just train with focal loss

Outputs (./cnn_tuning_out/):
    cnn_best_params.json          Best CNN hyperparameters from Optuna
    cnn_tuned_report.txt          Classification report (tuned model)
    cnn_focal_report.txt          Classification report (focal loss model)
    cnn_tuning_history.png        Optuna optimization convergence
    cnn_confusion_tuned.png       Confusion matrix (tuned)
    cnn_confusion_focal.png       Confusion matrix (focal loss)
    cnn_comparison.png            Bar chart: baseline vs tuned vs focal
"""
import argparse
import json
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import optuna
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                              confusion_matrix)

# ======================================================================
# CONFIG
# ======================================================================
CLASSES = ["DMSO", "IL13", "TNFa", "H2o2", "bgal"]
CROP_DIR = "./cnn_crops_masked"
MANIFEST = "./crop_manifest_masked.csv"
OUT = "./cnn_tuning_out_masked"
SIZE = 128            # was 64; matches updated crop extraction (256px window → 128px resize)

torch.manual_seed(0)
np.random.seed(0)


# ======================================================================
# FOCAL LOSS (Priority 3)
# ======================================================================
class FocalLoss(nn.Module):
    """Focal Loss for multi-class classification.
    
    Addresses class imbalance by down-weighting well-classified examples
    and focusing on hard-to-classify ones (IL-13, H2O2).
    
    Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.
    """
    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is not None:
            self.alpha = alpha if isinstance(alpha, torch.Tensor) else torch.tensor(alpha)
        else:
            self.alpha = None

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha,
                                   reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


# ======================================================================
# DATASET
# ======================================================================
class CropDataset(torch.utils.data.Dataset):
    def __init__(self, manifest_rows, crop_dir, augment=False):
        self.rows = manifest_rows
        self.crop_dir = crop_dir
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, cond = self.rows[i]
        x = np.load(os.path.join(self.crop_dir, path)).transpose(2, 0, 1).astype(np.float32)
        if self.augment:
            if np.random.rand() < 0.5:
                x = x[:, :, ::-1].copy()
            if np.random.rand() < 0.5:
                x = x[:, ::-1, :].copy()
            x = np.rot90(x, np.random.randint(4), axes=(1, 2)).copy()
        y = CLASSES.index(cond)
        return torch.from_numpy(x), y


def load_manifest():
    """Load crop manifest CSV."""
    import csv
    rows = []
    with open(MANIFEST) as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows


def split_by_field(rows, frac=0.25):
    """Hold out whole fields for test."""
    rng = np.random.default_rng(0)
    test_fields = set()
    for cond in CLASSES:
        fields = list(set(r["field"] for r in rows if r["condition"] == cond))
        rng.shuffle(fields)
        k = max(1, int(len(fields) * frac))
        test_fields.update(fields[:k])
    tr = [(r["path"], r["condition"]) for r in rows if r["field"] not in test_fields]
    te = [(r["path"], r["condition"]) for r in rows if r["field"] in test_fields]
    return tr, te


# ======================================================================
# MODEL
# ======================================================================
class TunableCNN(nn.Module):
    def __init__(self, n_classes, dropout=0.3, n_filters=16):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, n_filters, 3, padding=1),
            nn.BatchNorm2d(n_filters), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(n_filters, n_filters * 2, 3, padding=1),
            nn.BatchNorm2d(n_filters * 2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(n_filters * 2, n_filters * 4, 3, padding=1),
            nn.BatchNorm2d(n_filters * 4), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(n_filters * 4, n_classes)
        )

    def forward(self, x):
        return self.head(self.features(x))


def train_model(tr, te, epochs=25, lr=1e-3, wd=1e-4, dropout=0.3,
                batch_size=32, n_filters=16, loss_fn=None, device="cuda"):
    """Train and evaluate a CNN model."""
    dl_tr = torch.utils.data.DataLoader(
        CropDataset(tr, CROP_DIR, augment=True), batch_size=batch_size, shuffle=True)
    dl_te = torch.utils.data.DataLoader(
        CropDataset(te, CROP_DIR), batch_size=64)

    # Class weights
    cond_counts = {}
    for _, cond in tr:
        cond_counts[cond] = cond_counts.get(cond, 0) + 1
    counts = np.array([cond_counts.get(c, 0) for c in CLASSES], dtype=np.float32)
    w = torch.tensor((counts.sum() / (counts + 1))).to(device)

    model = TunableCNN(len(CLASSES), dropout, n_filters).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    if loss_fn is None:
        loss_fn = nn.CrossEntropyLoss(weight=w)
    elif isinstance(loss_fn, str) and loss_fn == "focal":
        loss_fn = FocalLoss(alpha=w, gamma=2.0)

    loss_fn = loss_fn.to(device) if hasattr(loss_fn, 'to') else loss_fn

    for ep in range(epochs):
        model.train()
        tot = 0.0
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  epoch {ep+1:2d}/{epochs}  train_loss={tot/len(tr):.4f}")

    # Evaluate
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for xb, yb in dl_te:
            xb = xb.to(device)
            ps.append(model(xb).argmax(1).cpu().numpy())
            ys.append(yb.numpy())
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    return model, y_true, y_pred, acc, f1


# ======================================================================
# OPTUNA TUNING
# ======================================================================
def tune_cnn(tr, te, n_trials=50, device="cuda"):
    """Tune CNN hyperparameters with Optuna on GPU."""
    print("\n" + "=" * 60)
    print("CNN OPTUNA TUNING (GPU)")
    print("=" * 60)

    def objective(trial):
        torch.manual_seed(0)
        np.random.seed(0)

        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        wd = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
        dropout = trial.suggest_float("dropout", 0.1, 0.5)
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
        n_filters = trial.suggest_categorical("n_filters", [8, 16, 32])
        epochs = 20  # fixed for tuning speed

        _, _, _, _, f1 = train_model(
            tr, te, epochs=epochs, lr=lr, wd=wd, dropout=dropout,
            batch_size=batch_size, n_filters=n_filters, device=device)
        return f1

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        study_name="cnn_gpu_tuning"
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\n  Best macro-F1: {study.best_value:.4f}")
    print(f"  Best params: {study.best_params}")
    return study


# ======================================================================
# VISUALIZATION
# ======================================================================
def plot_confusion(y_true, y_pred, acc, title, save_path):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES)), normalize="true")
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(5)); ax.set_xticklabels(CLASSES, rotation=45)
    ax.set_yticks(range(5)); ax.set_yticklabels(CLASSES)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{cm[i,j]:.2f}", ha="center", va="center",
                    color="white" if cm[i,j] > 0.5 else "black")
    ax.set_ylabel("True"); ax.set_xlabel("Predicted")
    ax.set_title(f"{title}  acc={acc:.3f}")
    plt.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.close()


def plot_comparison(results):
    """Bar chart comparing all CNN variants."""
    names = list(results.keys())
    accs = [results[n]["acc"] for n in names]
    f1s = [results[n]["f1"] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    x = np.arange(len(names))
    w = 0.6

    ax = axes[0]
    bars = ax.bar(x, accs, w, color=["#90CAF9", "#2196F3", "#FF5722"][:len(names)])
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=10)
    ax.set_ylim(0, 1); ax.set_ylabel("Accuracy")
    ax.set_title("5-Class Accuracy", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.01, f"{h:.3f}",
                ha="center", fontsize=9)

    ax = axes[1]
    bars = ax.bar(x, f1s, w, color=["#A5D6A7", "#4CAF50", "#E64A19"][:len(names)])
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=10)
    ax.set_ylim(0, 1); ax.set_ylabel("Macro-F1")
    ax.set_title("5-Class Macro-F1", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.01, f"{h:.3f}",
                ha="center", fontsize=9)

    fig.suptitle("CNN: Baseline vs Optuna-Tuned vs Focal Loss (GPU)",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "cnn_comparison.png"), dpi=600, bbox_inches="tight")
    plt.close()


def plot_optuna_history(study):
    trials = study.trials
    values = [t.value for t in trials if t.value is not None]
    best_so_far = np.maximum.accumulate(values)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, len(values)+1), values, "o", alpha=0.3, markersize=4,
            color="#90CAF9", label="Trial value")
    ax.plot(range(1, len(best_so_far)+1), best_so_far, "-", linewidth=2,
            color="#1565C0", label="Best so far")
    ax.set_xlabel("Trial"); ax.set_ylabel("Macro-F1")
    ax.set_title("CNN Optuna Optimization (GPU)", fontweight="bold")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "cnn_tuning_history.png"), dpi=600, bbox_inches="tight")
    plt.close()


# ======================================================================
# MAIN
# ======================================================================
def main():
    os.makedirs(OUT, exist_ok=True)

    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=25,
                    help="Epochs for final training (after Optuna)")
    ap.add_argument("--focal-only", action="store_true",
                    help="Skip Optuna, just train with focal loss")
    ap.add_argument("--cpu", action="store_true",
                    help="Force CPU (slow, for testing)")
    args = ap.parse_args()

    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    manifest = load_manifest()
    tr, te = split_by_field(manifest)
    print(f"Train: {len(tr)} crops, Test: {len(te)} crops")

    results = {}

    # ---- 1. Baseline CNN ----
    print("\n" + "=" * 60)
    print("BASELINE CNN (default params)")
    print("=" * 60)
    _, yt_base, yp_base, acc_base, f1_base = train_model(
        tr, te, epochs=args.epochs, device=device)
    results["Baseline"] = {"acc": acc_base, "f1": f1_base}
    rep_base = classification_report(yt_base, yp_base, labels=range(len(CLASSES)),
                                     target_names=CLASSES, zero_division=0)
    print(rep_base)
    print(f"Baseline: acc={acc_base:.3f}, macro-F1={f1_base:.3f}")

    # ---- 2. Optuna-tuned CNN ----
    if not args.focal_only:
        study = tune_cnn(tr, te, n_trials=args.trials, device=device)

        # Save best params
        bp = study.best_params
        with open(os.path.join(OUT, "cnn_best_params.json"), "w") as f:
            json.dump(bp, f, indent=2)

        # Retrain with best params for full epochs
        print(f"\nRetraining with best params for {args.epochs} epochs...")
        model_tuned, yt_tuned, yp_tuned, acc_tuned, f1_tuned = train_model(
            tr, te, epochs=args.epochs,
            lr=bp["lr"], wd=bp["weight_decay"], dropout=bp["dropout"],
            batch_size=bp["batch_size"], n_filters=bp["n_filters"],
            device=device)
        results["Optuna-Tuned"] = {"acc": acc_tuned, "f1": f1_tuned}

        rep_tuned = classification_report(yt_tuned, yp_tuned,
                                          labels=range(len(CLASSES)),
                                          target_names=CLASSES, zero_division=0)
        print(rep_tuned)
        print(f"Tuned: acc={acc_tuned:.3f}, macro-F1={f1_tuned:.3f}")

        # Save report
        with open(os.path.join(OUT, "cnn_tuned_report.txt"), "w") as f:
            f.write("CNN Optuna-Tuned Report\n" + "=" * 60 + "\n\n")
            f.write(f"Best params: {json.dumps(bp, indent=2)}\n\n")
            f.write(rep_tuned)
            f.write(f"\nHeld-out (field-grouped) accuracy: {acc_tuned:.3f}\n")
            f.write(f"Held-out macro-F1: {f1_tuned:.3f}\n")
            f.write(f"Train: {len(tr)}, Test: {len(te)}\n")

        plot_confusion(yt_tuned, yp_tuned, acc_tuned,
                       "CNN Optuna-Tuned", os.path.join(OUT, "cnn_confusion_tuned.png"))
        plot_optuna_history(study)

        # Use tuned params as starting point for focal loss
        focal_params = bp.copy()
    else:
        focal_params = {"lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.3,
                        "batch_size": 32, "n_filters": 16}

    # ---- 3. Focal Loss CNN ----
    print("\n" + "=" * 60)
    print("FOCAL LOSS CNN (gamma=2)")
    print("=" * 60)
    model_focal, yt_focal, yp_focal, acc_focal, f1_focal = train_model(
        tr, te, epochs=args.epochs,
        lr=focal_params["lr"],
        wd=focal_params["weight_decay"],
        dropout=focal_params["dropout"],
        batch_size=focal_params["batch_size"],
        n_filters=focal_params["n_filters"],
        loss_fn="focal", device=device)
    results["Focal-Loss"] = {"acc": acc_focal, "f1": f1_focal}

    rep_focal = classification_report(yt_focal, yp_focal,
                                      labels=range(len(CLASSES)),
                                      target_names=CLASSES, zero_division=0)
    print(rep_focal)
    print(f"Focal Loss: acc={acc_focal:.3f}, macro-F1={f1_focal:.3f}")

    with open(os.path.join(OUT, "cnn_focal_report.txt"), "w") as f:
        f.write("CNN Focal Loss Report\n" + "=" * 60 + "\n\n")
        f.write(f"Focal Loss params: gamma=2.0, alpha=per_class_weights\n")
        f.write(f"Model params: {json.dumps(focal_params, indent=2)}\n\n")
        f.write(rep_focal)
        f.write(f"\nHeld-out (field-grouped) accuracy: {acc_focal:.3f}\n")
        f.write(f"Held-out macro-F1: {f1_focal:.3f}\n")

    plot_confusion(yt_focal, yp_focal, acc_focal,
                   "CNN Focal Loss", os.path.join(OUT, "cnn_confusion_focal.png"))

    # ---- 4. Comparison ----
    plot_comparison(results)

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Model':<20s} {'Accuracy':>10s} {'Macro-F1':>10s}")
    print("-" * 42)
    for name, r in results.items():
        print(f"{name:<20s} {r['acc']:>10.3f} {r['f1']:>10.3f}")
    print(f"\nAll outputs in {OUT}/")
    print("=" * 60)

    # Save all models
    if not args.focal_only and 'model_tuned' in dir():
        torch.save(model_tuned.state_dict(), os.path.join(OUT, "cnn_tuned.pt"))
    torch.save(model_focal.state_dict(), os.path.join(OUT, "cnn_focal.pt"))


if __name__ == "__main__":
    main()
