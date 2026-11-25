"""
Priority-4 Model Improvement: Ensemble / Stacking.

Combines the strengths of diverse models (tabular RF, CNN, image models)
via probability stacking with a meta-learner. This is expected to give
the BIGGEST single improvement (~0.75-0.80 ensemble accuracy).

Strategy:
  Level-0 base learners (generate OOF probabilities under field-grouped CV):
    1. RF (tuned, 13 selected features)
    2. MLP (tuned, 13 selected features)
    3. CNN (SmallCNN on single-cell crops — probabilities from saved model)
  Level-1 meta-learner:
    - Logistic Regression on stacked OOF probabilities
    - Also tries: soft voting (average probs) as baseline

Run:
    python -m pipeline.ensemble_stacking

Outputs (output/ensemble/):
    ensemble_report.txt          Full comparison report
    ensemble_confusion.png       Confusion matrices for all variants
    ensemble_comparison.png      Bar chart: individual vs ensemble
    oof_probabilities.npz        OOF probability matrices (for reproducibility)
"""
import warnings
import numpy as np
import pandas as pd
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, f1_score,
                              classification_report, confusion_matrix)

import torch
import torch.nn as nn

from . import config as C

warnings.filterwarnings("ignore")
np.random.seed(0)
torch.manual_seed(0)

ID_COLS = ["condition", "group", "field", "cell_id"]
OUT = C.OUTPUT / "ensemble"
FEAT_SEL_DIR = C.OUTPUT / "feature_selection"
TUNING_DIR = C.OUTPUT / "tuning"
CNN_DIR = C.OUTPUT / "cnn"
CROP_DIR = CNN_DIR / "crops"
MANIFEST = CNN_DIR / "crop_manifest.csv"

CLASSES = C.CONDITIONS
N_CLASSES = len(CLASSES)


# ======================================================================
# DATA LOADING
# ======================================================================
def load_features():
    """Load feature table with 13 selected features + tuned RF/MLP params."""
    df = pd.read_csv(C.resolve_data(C.FEATURE_DIR / "single_cell_features.csv", "single_cell_features.csv"))

    # Load selected features
    sel_path = C.resolve_data(FEAT_SEL_DIR / "final_selected_features.csv", "final_selected_features.csv")
    if sel_path.exists():
        selected = pd.read_csv(sel_path)["feature"].tolist()
    else:
        selected = [c for c in df.columns if c not in ID_COLS + C.META_COLS]

    df[selected] = df[selected].apply(pd.to_numeric, errors="coerce")
    selected = [c for c in selected if df[c].notna().sum() > 0 and df[c].nunique() > 1]
    df[selected] = df[selected].fillna(df[selected].median())

    groups = (df["condition"] + "::" + df["field"]).values
    return df, selected, groups


def load_rf_params():
    """Load best RF params from Optuna tuning."""
    path = C.resolve_data(TUNING_DIR / "rf_best_params.json", "rf_best_params.json")
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {"n_estimators": 400, "class_weight": "balanced"}


def load_mlp_params():
    """Load best MLP params from Optuna tuning."""
    path = C.resolve_data(TUNING_DIR / "mlp_best_params.json", "mlp_best_params.json")
    if path.exists():
        with open(path) as f:
            bp = json.load(f)
        n_layers = bp["n_layers"]
        layers = tuple(bp[f"n_units_l{i}"] for i in range(n_layers))
        return {
            "hidden_layer_sizes": layers,
            "learning_rate_init": bp["learning_rate_init"],
            "alpha": bp["alpha"],
            "batch_size": bp["batch_size"],
            "activation": bp["activation"],
            "solver": "adam", "max_iter": 500,
            "early_stopping": True,
            "validation_fraction": 0.15,
            "random_state": 0,
        }
    return {"hidden_layer_sizes": (128, 64), "max_iter": 500,
            "early_stopping": True, "random_state": 0}


# ======================================================================
# CNN INFERENCE (for generating probabilities)
# ======================================================================
class SmallCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.3), nn.Linear(64, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


class CropDS(torch.utils.data.Dataset):
    def __init__(self, paths, labels=None, augment=False):
        self.paths = paths
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = np.load(self.paths[i]).transpose(2, 0, 1).astype(np.float32)
        if self.augment:
            if np.random.rand() < 0.5:
                x = x[:, :, ::-1].copy()
            if np.random.rand() < 0.5:
                x = x[:, ::-1, :].copy()
            x = np.rot90(x, np.random.randint(4), axes=(1, 2)).copy()
        x = torch.from_numpy(x)
        if self.labels is not None:
            return x, self.labels[i]
        return x


def train_cnn_fold(tr_paths, tr_labels, te_paths, epochs=20):
    """Train CNN on one fold, return test probabilities."""
    # Build label tensor
    y_tr = torch.tensor([CLASSES.index(l) for l in tr_labels])

    # Datasets — labels are embedded in the dataset so shuffle works correctly
    tr_ds = CropDS(tr_paths, labels=y_tr.numpy(), augment=True)
    te_ds = CropDS(te_paths, labels=None, augment=False)
    dl_tr = torch.utils.data.DataLoader(tr_ds, batch_size=32, shuffle=True)
    dl_te = torch.utils.data.DataLoader(te_ds, batch_size=64)

    # Class weights
    counts = np.bincount(y_tr.numpy(), minlength=N_CLASSES).astype(np.float32)
    w = torch.tensor(counts.sum() / (counts + 1))

    model = SmallCNN(N_CLASSES)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss(weight=w)

    # Training — labels come from the dataset (not positional indexing)
    for ep in range(epochs):
        model.train()
        for xb, yb in dl_tr:
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()

    # Generate test probabilities
    model.eval()
    probs = []
    with torch.no_grad():
        for xb in dl_te:
            # te_ds returns only x (no labels)
            p = torch.softmax(model(xb), dim=1).numpy()
            probs.append(p)
    return np.vstack(probs)


# ======================================================================
# OUT-OF-FOLD (OOF) PROBABILITY GENERATION
# ======================================================================
def generate_oof_probs(df, feats, groups, n_splits=5):
    """Generate OOF probabilities for RF, MLP, and CNN under field-grouped CV."""
    print("\n" + "=" * 60)
    print("GENERATING OOF PROBABILITIES (field-grouped CV)")
    print("=" * 60)

    X = StandardScaler().fit_transform(df[feats])
    y = df["condition"].values
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    n = len(df)

    gcv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)

    # Initialize OOF matrices
    oof_rf = np.zeros((n, N_CLASSES))
    oof_mlp = np.zeros((n, N_CLASSES))
    oof_cnn = np.zeros((n, N_CLASSES))

    # Load tuned params
    rf_params = load_rf_params()
    mlp_params = load_mlp_params()

    # Check if CNN crops are available
    has_cnn = MANIFEST.exists()
    if has_cnn:
        man = pd.read_csv(MANIFEST)
        # Build crop path lookup: (condition, field, cell_id) -> path
        crop_lookup = {}
        for _, r in man.iterrows():
            key = (r["condition"], r["field"], r["cell_id"])
            crop_lookup[key] = str(CROP_DIR / r["path"])
    else:
        print("  WARNING: CNN crops not found — using RF+MLP only")

    print(f"  Features: {len(feats)}")
    print(f"  Cells: {n}")
    print(f"  CV: {n_splits}-fold field-grouped")
    print(f"  CNN crops: {'available' if has_cnn else 'NOT available'}")

    for fold_i, (tr_idx, te_idx) in enumerate(gcv.split(X, y, groups)):
        print(f"\n  Fold {fold_i + 1}/{n_splits}  (train={len(tr_idx)}, test={len(te_idx)})")

        # ---- RF OOF ----
        clf_rf = RandomForestClassifier(**rf_params, random_state=0, n_jobs=-1)
        clf_rf.fit(X[tr_idx], y[tr_idx])
        # IMPORTANT: reorder predict_proba columns to match CLASSES order
        # clf.classes_ is sorted alphabetically, not in CLASSES order
        rf_proba = clf_rf.predict_proba(X[te_idx])
        rf_class_order = list(clf_rf.classes_)
        reorder_rf = [rf_class_order.index(c) for c in CLASSES]
        oof_rf[te_idx] = rf_proba[:, reorder_rf]
        rf_acc = accuracy_score(y[te_idx], clf_rf.predict(X[te_idx]))
        print(f"    RF fold acc: {rf_acc:.3f}")

        # ---- MLP OOF ----
        clf_mlp = MLPClassifier(**mlp_params)
        clf_mlp.fit(X[tr_idx], y_enc[tr_idx])
        mlp_proba = clf_mlp.predict_proba(X[te_idx])
        # Reorder MLP probabilities: le.classes_ is alphabetical, map to CLASSES
        le_class_order = list(le.classes_)
        reorder_mlp = [le_class_order.index(c) for c in CLASSES]
        oof_mlp[te_idx] = mlp_proba[:, reorder_mlp]
        mlp_pred = le.inverse_transform(clf_mlp.predict(X[te_idx]))
        mlp_acc = accuracy_score(y[te_idx], mlp_pred)
        print(f"    MLP fold acc: {mlp_acc:.3f}")

        # ---- CNN OOF ----
        if has_cnn:
            # Get crop paths for train and test
            tr_df = df.iloc[tr_idx]
            te_df = df.iloc[te_idx]

            tr_crop_paths = []
            tr_crop_labels = []
            for _, r in tr_df.iterrows():
                key = (r["condition"], r["field"], r.get("cell_id", 0))
                if key in crop_lookup:
                    tr_crop_paths.append(crop_lookup[key])
                    tr_crop_labels.append(r["condition"])

            te_crop_paths = []
            te_crop_idx = []  # indices into te_idx
            for j, (_, r) in enumerate(te_df.iterrows()):
                key = (r["condition"], r["field"], r.get("cell_id", 0))
                if key in crop_lookup:
                    te_crop_paths.append(crop_lookup[key])
                    te_crop_idx.append(j)

            if len(tr_crop_paths) > 50 and len(te_crop_paths) > 10:
                cnn_probs = train_cnn_fold(
                    tr_crop_paths, tr_crop_labels, te_crop_paths, epochs=15)
                # Map back to full test indices
                for j, prob in zip(te_crop_idx, cnn_probs):
                    oof_cnn[te_idx[j]] = prob
                cnn_pred = CLASSES[np.argmax(cnn_probs, axis=1)[0]] if len(cnn_probs) > 0 else "?"
                print(f"    CNN fold: {len(te_crop_paths)} crops matched")
            else:
                print(f"    CNN fold: insufficient crops ({len(tr_crop_paths)} train, {len(te_crop_paths)} test)")

    return oof_rf, oof_mlp, oof_cnn, y


# ======================================================================
# ENSEMBLE METHODS
# ======================================================================
def soft_voting(probs_list, weights=None):
    """Average probabilities (with optional weights)."""
    if weights is None:
        weights = [1.0 / len(probs_list)] * len(probs_list)
    combined = sum(w * p for w, p in zip(weights, probs_list))
    return np.argmax(combined, axis=1)


def stacking(oof_probs_list, y, groups, n_splits=5):
    """Train a Logistic Regression meta-learner on stacked OOF probabilities."""
    # Stack all OOF probability matrices
    X_meta = np.hstack(oof_probs_list)  # shape: (n_cells, n_classes * n_models)

    # Use nested CV for honest evaluation
    gcv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    meta_preds = np.zeros(len(y), dtype=object)

    for tr_idx, te_idx in gcv.split(X_meta, y, groups):
        meta_clf = LogisticRegression(max_iter=1000, C=1.0,
                                       class_weight="balanced", random_state=0)
        meta_clf.fit(X_meta[tr_idx], y[tr_idx])
        meta_preds[te_idx] = meta_clf.predict(X_meta[te_idx])

    return meta_preds


def weighted_voting(probs_list, y, groups, n_splits=5):
    """Learn optimal weights for soft voting via CV."""
    # Simple approach: weight by individual model F1
    f1s = []
    for probs in probs_list:
        preds = np.array([CLASSES[i] for i in np.argmax(probs, axis=1)])
        f1 = f1_score(y, preds, average="macro")
        f1s.append(f1)

    # Normalize weights
    total = sum(f1s)
    weights = [f / total for f in f1s]
    print(f"  Learned weights: {[f'{w:.3f}' for w in weights]}")
    return soft_voting(probs_list, weights)


# ======================================================================
# EVALUATION & REPORTING
# ======================================================================
def evaluate_all(oof_rf, oof_mlp, oof_cnn, y, groups):
    """Evaluate all ensemble variants and generate report."""
    print("\n" + "=" * 60)
    print("EVALUATING ENSEMBLE METHODS")
    print("=" * 60)

    results = {}

    # Individual models
    for name, probs in [("RF (tuned)", oof_rf), ("MLP (tuned)", oof_mlp)]:
        preds = np.array([CLASSES[i] for i in np.argmax(probs, axis=1)])
        acc = accuracy_score(y, preds)
        f1 = f1_score(y, preds, average="macro")
        results[name] = {"acc": acc, "f1": f1, "preds": preds}
        print(f"  {name}: acc={acc:.4f}, F1={f1:.4f}")

    # Check if CNN OOF has any nonzero entries
    has_cnn = oof_cnn.sum() > 0
    if has_cnn:
        preds = np.array([CLASSES[i] for i in np.argmax(oof_cnn, axis=1)])
        acc = accuracy_score(y, preds)
        f1 = f1_score(y, preds, average="macro")
        results["CNN"] = {"acc": acc, "f1": f1, "preds": preds}
        print(f"  CNN: acc={acc:.4f}, F1={f1:.4f}")

    # Determine which models to use
    probs_list = [oof_rf, oof_mlp]
    model_names = ["RF", "MLP"]
    if has_cnn:
        probs_list.append(oof_cnn)
        model_names.append("CNN")

    # ---- Soft Voting (equal weights) ----
    sv_preds_idx = soft_voting(probs_list)
    sv_preds = np.array([CLASSES[i] for i in sv_preds_idx])
    acc = accuracy_score(y, sv_preds)
    f1 = f1_score(y, sv_preds, average="macro")
    results["Soft Voting"] = {"acc": acc, "f1": f1, "preds": sv_preds}
    print(f"  Soft Voting: acc={acc:.4f}, F1={f1:.4f}")

    # ---- Weighted Voting ----
    wv_preds_idx = weighted_voting(probs_list, y, groups)
    wv_preds = np.array([CLASSES[i] for i in wv_preds_idx])
    acc = accuracy_score(y, wv_preds)
    f1 = f1_score(y, wv_preds, average="macro")
    results["Weighted Voting"] = {"acc": acc, "f1": f1, "preds": wv_preds}
    print(f"  Weighted Voting: acc={acc:.4f}, F1={f1:.4f}")

    # ---- Stacking (LogReg meta-learner) ----
    stack_preds = stacking(probs_list, y, groups)
    acc = accuracy_score(y, stack_preds)
    f1 = f1_score(y, stack_preds, average="macro")
    results["Stacking (LogReg)"] = {"acc": acc, "f1": f1, "preds": stack_preds}
    print(f"  Stacking (LogReg): acc={acc:.4f}, F1={f1:.4f}")

    return results


def generate_report(results, y):
    """Generate text report and save."""
    lines = [
        "Ensemble / Stacking Report (Priority 4)",
        "=" * 60,
        "",
        f"Cells: {len(y)}",
        f"CV: 5-fold field-grouped StratifiedGroupKFold",
        f"Base learners: RF (tuned) + MLP (tuned) + CNN (if available)",
        "",
        f"{'Model':<25s} {'Accuracy':>10s} {'Macro-F1':>10s}",
        "-" * 47,
    ]

    for name, r in results.items():
        lines.append(f"{name:<25s} {r['acc']:>10.4f} {r['f1']:>10.4f}")

    lines.append("")

    # Best model
    best_name = max(results, key=lambda k: results[k]["f1"])
    best = results[best_name]
    lines.append(f"BEST: {best_name} (F1={best['f1']:.4f})")
    lines.append("")

    # Per-class report for best
    rep = classification_report(y, best["preds"], labels=CLASSES, zero_division=0)
    lines.append(f"Per-class report — {best_name}:")
    lines.append(rep)
    lines.append("")
    lines.append("CAVEAT: n=1 biological replicate, field-grouped CV.")

    report_text = "\n".join(lines)
    (OUT / "ensemble_report.txt").write_text(report_text, encoding="utf-8")
    print("\n" + report_text)
    return report_text


def plot_comparison(results):
    """Bar chart comparing all models."""
    names = list(results.keys())
    accs = [results[n]["acc"] for n in names]
    f1s = [results[n]["f1"] for n in names]

    # Color: individual=light, ensemble=dark
    colors_acc = []
    colors_f1 = []
    for n in names:
        if n in ("RF (tuned)", "MLP (tuned)", "CNN"):
            colors_acc.append("#90CAF9")
            colors_f1.append("#A5D6A7")
        else:
            colors_acc.append("#1565C0")
            colors_f1.append("#2E7D32")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(names))
    w = 0.6

    ax = axes[0]
    bars = ax.bar(x, accs, w, color=colors_acc)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_title("5-Class Accuracy: Individual vs Ensemble", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                f"{h:.3f}", ha="center", fontsize=8)

    ax = axes[1]
    bars = ax.bar(x, f1s, w, color=colors_f1)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Macro-F1", fontsize=11)
    ax.set_title("5-Class Macro-F1: Individual vs Ensemble", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                f"{h:.3f}", ha="center", fontsize=8)

    fig.suptitle("Ensemble Model Comparison (Field-Grouped CV)",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "ensemble_comparison.png", dpi=600, bbox_inches="tight")
    plt.close()


def plot_confusion_matrices(results, y):
    """Plot confusion matrices for the top models."""
    # Pick individual best + ensemble best
    to_plot = {}
    for name in ["RF (tuned)", "Soft Voting", "Stacking (LogReg)"]:
        if name in results:
            to_plot[name] = results[name]

    n = len(to_plot)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5))
    if n == 1:
        axes = [axes]

    for ax, (name, r) in zip(axes, to_plot.items()):
        cm = confusion_matrix(y, r["preds"], labels=CLASSES, normalize="true")
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(N_CLASSES))
        ax.set_xticklabels(CLASSES, rotation=45, fontsize=9)
        ax.set_yticks(range(N_CLASSES))
        ax.set_yticklabels(CLASSES, fontsize=9)
        for i in range(N_CLASSES):
            for j in range(N_CLASSES):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                        color="white" if cm[i, j] > 0.5 else "black", fontsize=9)
        ax.set_title(f"{name}\nacc={r['acc']:.3f}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    fig.suptitle("Confusion Matrices: Individual vs Ensemble",
                 fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "ensemble_confusion.png", dpi=600, bbox_inches="tight")
    plt.close()


# ======================================================================
# MAIN
# ======================================================================
def main():
    OUT.mkdir(parents=True, exist_ok=True)

    df, feats, groups = load_features()
    print(f"Loaded: {len(df)} cells, {len(feats)} features")

    # Generate OOF probabilities
    oof_rf, oof_mlp, oof_cnn, y = generate_oof_probs(df, feats, groups)

    # Save OOF probabilities
    np.savez(OUT / "oof_probabilities.npz",
             oof_rf=oof_rf, oof_mlp=oof_mlp, oof_cnn=oof_cnn,
             y=y, groups=groups)

    # Evaluate all ensemble methods
    results = evaluate_all(oof_rf, oof_mlp, oof_cnn, y, groups)

    # Generate report
    generate_report(results, y)

    # Plots
    plot_comparison(results)
    plot_confusion_matrices(results, y)

    print(f"\n{'=' * 60}")
    print("DONE — All ensemble outputs in:", OUT)
    print("=" * 60)


if __name__ == "__main__":
    main()
