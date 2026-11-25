"""
Priority-2 Model Improvement: Optuna Hyperparameter Tuning.

Systematically searches the hyperparameter space for RF, MLP, and CNN
using Bayesian optimisation (TPE sampler) with field-grouped CV.

Uses the 13 selected features from Priority 1 (feature_selection.py).

Run:
    python -m pipeline.optuna_tuning              # tune all models
    python -m pipeline.optuna_tuning --model rf   # tune RF only
    python -m pipeline.optuna_tuning --model mlp  # tune MLP only
    python -m pipeline.optuna_tuning --model cnn  # tune CNN only
    python -m pipeline.optuna_tuning --trials 50  # fewer trials (faster)

Outputs (output/tuning/):
    rf_best_params.json          Best RF hyperparameters
    mlp_best_params.json         Best MLP hyperparameters
    cnn_best_params.json         Best CNN hyperparameters
    tuning_report.txt            Full comparison: baseline → tuned
    optuna_optimization_history.png   Optimization convergence
    tuned_vs_baseline.png        Bar chart: baseline vs tuned performance
    per_class_improvement.png    Per-class F1 changes
"""
import argparse
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

import optuna
from optuna.pruners import MedianPruner

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import (accuracy_score, f1_score,
                              classification_report, confusion_matrix)

from . import config as C

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

ID_COLS = ["condition", "group", "field", "cell_id"]
OUT = C.OUTPUT / "tuning"
FEAT_SEL_DIR = C.OUTPUT / "feature_selection"


# ======================================================================
# DATA LOADING
# ======================================================================
def load_data():
    """Load feature table with the 13 selected features from Priority 1."""
    df = pd.read_csv(C.resolve_data(C.FEATURE_DIR / "single_cell_features.csv", "single_cell_features.csv"))

    # Load selected features from Priority 1
    sel_path = C.resolve_data(FEAT_SEL_DIR / "final_selected_features.csv", "final_selected_features.csv")
    if sel_path.exists():
        sel_df = pd.read_csv(sel_path)
        selected_feats = sel_df["feature"].tolist()
        print(f"  Using {len(selected_feats)} selected features from Priority 1")
    else:
        # Fallback: use all features
        selected_feats = [c for c in df.columns if c not in ID_COLS + C.META_COLS]
        print(f"  WARNING: feature_selection output not found, using all {len(selected_feats)} features")

    # Clean features
    df[selected_feats] = df[selected_feats].apply(pd.to_numeric, errors="coerce")
    selected_feats = [c for c in selected_feats
                      if df[c].notna().sum() > 0 and df[c].nunique() > 1]
    df[selected_feats] = df[selected_feats].fillna(df[selected_feats].median())

    # Groups for field-grouped CV
    groups = (df["condition"] + "::" + df["field"]).values

    return df, selected_feats, groups


def _grouped_cv_score(clf, X, y, groups, n_splits=5, n_jobs=-1):
    """Field-grouped CV returning (accuracy, macro-F1, predictions)."""
    gcv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
    yp = cross_val_predict(clf, X, y, cv=gcv, groups=groups, n_jobs=n_jobs)
    return accuracy_score(y, yp), f1_score(y, yp, average="macro"), yp


# ======================================================================
# RF TUNING
# ======================================================================
def tune_rf(X, y, groups, n_trials=100):
    """Tune Random Forest with Optuna."""
    print("\n" + "=" * 60)
    print("TUNING: Random Forest")
    print("=" * 60)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 30),
            "max_features": trial.suggest_categorical(
                "max_features", ["sqrt", "log2", 0.3, 0.5, 0.7, 1.0]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "class_weight": trial.suggest_categorical(
                "class_weight", ["balanced", "balanced_subsample"]),
            "criterion": trial.suggest_categorical(
                "criterion", ["gini", "entropy"]),
        }
        clf = RandomForestClassifier(**params, random_state=0, n_jobs=-1)
        acc, f1, _ = _grouped_cv_score(clf, X, y, groups)
        return f1  # Optimise macro-F1 (better for imbalanced)

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        study_name="rf_tuning"
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\n  Best macro-F1: {study.best_value:.4f}")
    print(f"  Best params: {study.best_params}")

    return study


# ======================================================================
# MLP TUNING
# ======================================================================
def tune_mlp(X, y, groups, n_trials=100):
    """Tune MLP Classifier with Optuna.
    
    Note: MLP with early_stopping requires integer-encoded labels
    (sklearn bug: np.isnan fails on string predictions in Python 3.9).
    """
    print("\n" + "=" * 60)
    print("TUNING: MLP Classifier")
    print("=" * 60)

    # Encode string labels as integers for MLP compatibility
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    def objective(trial):
        n_layers = trial.suggest_int("n_layers", 1, 3)
        layers = []
        for i in range(n_layers):
            layers.append(trial.suggest_int(f"n_units_l{i}", 16, 256))
        params = {
            "hidden_layer_sizes": tuple(layers),
            "learning_rate_init": trial.suggest_float(
                "learning_rate_init", 1e-4, 1e-2, log=True),
            "alpha": trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64, 128]),
            "activation": trial.suggest_categorical(
                "activation", ["relu", "tanh"]),
            "solver": "adam",
            "max_iter": 500,
            "early_stopping": True,
            "validation_fraction": 0.15,
            "random_state": 0,
        }
        clf = MLPClassifier(**params)
        acc, f1, _ = _grouped_cv_score(clf, X, y_enc, groups, n_jobs=1)
        return f1

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        study_name="mlp_tuning"
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\n  Best macro-F1: {study.best_value:.4f}")
    print(f"  Best params: {study.best_params}")

    return study


# ======================================================================
# CNN TUNING (CPU-friendly, quick)
# ======================================================================
def tune_cnn(n_trials=50):
    """Tune the SmallCNN hyperparameters with Optuna.
    
    Uses the existing crop data from cnn_benchmark.py.
    Since CNN training is slower, uses fewer trials by default.
    """
    import torch
    import torch.nn as nn

    CNN_DIR = C.OUTPUT / "cnn"
    CROP_DIR = CNN_DIR / "crops"
    MANIFEST = CNN_DIR / "crop_manifest.csv"

    if not MANIFEST.exists():
        print("  CNN crop manifest not found — skipping CNN tuning.")
        print("  Run `python -m pipeline.cnn_benchmark` first to create crops.")
        return None

    print("\n" + "=" * 60)
    print("TUNING: CNN (SmallCNN)")
    print("=" * 60)

    man = pd.read_csv(MANIFEST)
    CLASSES = C.CONDITIONS
    SIZE = 64

    class CropDS(torch.utils.data.Dataset):
        def __init__(self, sub, augment=False):
            self.sub = sub.reset_index(drop=True)
            self.augment = augment

        def __len__(self):
            return len(self.sub)

        def __getitem__(self, i):
            r = self.sub.iloc[i]
            x = np.load(CROP_DIR / r["path"]).transpose(2, 0, 1).astype(np.float32)
            if self.augment:
                if np.random.rand() < 0.5:
                    x = x[:, :, ::-1].copy()
                if np.random.rand() < 0.5:
                    x = x[:, ::-1, :].copy()
                x = np.rot90(x, np.random.randint(4), axes=(1, 2)).copy()
            y = CLASSES.index(r["condition"])
            return torch.from_numpy(x), y

    def _split_by_field(m, frac=0.25):
        rng = np.random.default_rng(0)
        test_idx = []
        for cond in CLASSES:
            fields = m[m.condition == cond]["field"].unique()
            rng.shuffle(fields)
            k = max(1, int(len(fields) * frac))
            test_idx.append(set(fields[:k]))
        test_fields = set().union(*test_idx)
        return m[~m.field.isin(test_fields)], m[m.field.isin(test_fields)]

    class TunableCNN(nn.Module):
        def __init__(self, n_classes, dropout, n_filters):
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

    def objective(trial):
        torch.manual_seed(0)
        np.random.seed(0)

        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        wd = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
        dropout = trial.suggest_float("dropout", 0.1, 0.5)
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
        n_filters = trial.suggest_categorical("n_filters", [8, 16, 32])
        epochs = 20  # Fixed for tuning speed

        tr, te = _split_by_field(man)
        dl_tr = torch.utils.data.DataLoader(
            CropDS(tr, augment=True), batch_size=batch_size, shuffle=True)
        dl_te = torch.utils.data.DataLoader(CropDS(te), batch_size=64)

        # Class weights
        counts = tr["condition"].value_counts().reindex(CLASSES).fillna(0).values
        w = torch.tensor((counts.sum() / (counts + 1)).astype(np.float32))

        model = TunableCNN(len(CLASSES), dropout, n_filters)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        lossf = nn.CrossEntropyLoss(weight=w)

        for ep in range(epochs):
            model.train()
            for xb, yb in dl_tr:
                opt.zero_grad()
                loss = lossf(model(xb), yb)
                loss.backward()
                opt.step()

        # Evaluate
        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for xb, yb in dl_te:
                ps.append(model(xb).argmax(1).numpy())
                ys.append(yb.numpy())
        y_true = np.concatenate(ys)
        y_pred = np.concatenate(ps)
        return f1_score(y_true, y_pred, average="macro")

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=MedianPruner(n_startup_trials=5),
        study_name="cnn_tuning"
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\n  Best macro-F1: {study.best_value:.4f}")
    print(f"  Best params: {study.best_params}")

    return study


# ======================================================================
# COMPARISON & VISUALISATION
# ======================================================================
def evaluate_and_report(df, feats, groups, studies):
    """Compare baseline vs Optuna-tuned models and generate report + plots."""
    OUT.mkdir(parents=True, exist_ok=True)
    X = StandardScaler().fit_transform(df[feats])
    y = df["condition"].values

    results = {}

    # ---- RF ----
    # Baseline RF (default params, selected features)
    clf_base = RandomForestClassifier(
        n_estimators=400, random_state=0, class_weight="balanced", n_jobs=-1)
    acc_base, f1_base, yp_base = _grouped_cv_score(clf_base, X, y, groups)
    results["rf_baseline"] = {"acc": acc_base, "f1": f1_base, "yp": yp_base}

    if "rf" in studies and studies["rf"] is not None:
        bp = studies["rf"].best_params
        clf_tuned = RandomForestClassifier(**bp, random_state=0, n_jobs=-1)
        acc_t, f1_t, yp_t = _grouped_cv_score(clf_tuned, X, y, groups)
        results["rf_tuned"] = {"acc": acc_t, "f1": f1_t, "yp": yp_t, "params": bp}

        # Save best params
        with open(OUT / "rf_best_params.json", "w") as f:
            json.dump(bp, f, indent=2, default=str)

    # ---- MLP ----
    # Encode labels for MLP (sklearn bug: np.isnan fails on string preds)
    le = LabelEncoder()
    le.fit(y)
    y_enc = le.transform(y)

    # Baseline MLP
    clf_base_mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64), max_iter=500,
        early_stopping=True, random_state=0)
    acc_base_mlp, f1_base_mlp, yp_base_mlp_enc = _grouped_cv_score(
        clf_base_mlp, X, y_enc, groups, n_jobs=1)
    # Decode back to string labels for per-class reports
    yp_base_mlp = le.inverse_transform(yp_base_mlp_enc)
    results["mlp_baseline"] = {"acc": acc_base_mlp, "f1": f1_base_mlp, "yp": yp_base_mlp}

    if "mlp" in studies and studies["mlp"] is not None:
        bp_mlp = studies["mlp"].best_params
        # Reconstruct hidden_layer_sizes from Optuna params
        n_layers = bp_mlp["n_layers"]
        layers = tuple(bp_mlp[f"n_units_l{i}"] for i in range(n_layers))
        mlp_params = {
            "hidden_layer_sizes": layers,
            "learning_rate_init": bp_mlp["learning_rate_init"],
            "alpha": bp_mlp["alpha"],
            "batch_size": bp_mlp["batch_size"],
            "activation": bp_mlp["activation"],
            "solver": "adam",
            "max_iter": 500,
            "early_stopping": True,
            "validation_fraction": 0.15,
            "random_state": 0,
        }
        clf_tuned_mlp = MLPClassifier(**mlp_params)
        acc_t_mlp, f1_t_mlp, yp_t_mlp_enc = _grouped_cv_score(
            clf_tuned_mlp, X, y_enc, groups, n_jobs=1)
        yp_t_mlp = le.inverse_transform(yp_t_mlp_enc)
        results["mlp_tuned"] = {"acc": acc_t_mlp, "f1": f1_t_mlp, "yp": yp_t_mlp,
                                 "params": {**bp_mlp, "hidden_layer_sizes": str(layers)}}

        with open(OUT / "mlp_best_params.json", "w") as f:
            json.dump({**bp_mlp, "hidden_layer_sizes": str(layers)}, f,
                      indent=2, default=str)

    # ---- Build report text ----
    lines = [
        "Optuna Hyperparameter Tuning Report",
        "=" * 60,
        "",
        f"Features: {len(feats)} (selected from Priority 1)",
        f"Cells: {len(y)}",
        f"CV: 5-fold field-grouped StratifiedGroupKFold",
        "",
    ]

    lines.append(f"{'Model':<25s} {'Accuracy':>10s} {'Macro-F1':>10s} {'Δ F1':>8s}")
    lines.append("-" * 55)

    # RF row
    lines.append(f"{'RF baseline':<25s} {results['rf_baseline']['acc']:>10.4f} "
                 f"{results['rf_baseline']['f1']:>10.4f} {'':>8s}")
    if "rf_tuned" in results:
        delta = results["rf_tuned"]["f1"] - results["rf_baseline"]["f1"]
        lines.append(f"{'RF tuned (Optuna)':<25s} {results['rf_tuned']['acc']:>10.4f} "
                     f"{results['rf_tuned']['f1']:>10.4f} {delta:>+8.4f}")

    # MLP row
    lines.append(f"{'MLP baseline':<25s} {results['mlp_baseline']['acc']:>10.4f} "
                 f"{results['mlp_baseline']['f1']:>10.4f} {'':>8s}")
    if "mlp_tuned" in results:
        delta = results["mlp_tuned"]["f1"] - results["mlp_baseline"]["f1"]
        lines.append(f"{'MLP tuned (Optuna)':<25s} {results['mlp_tuned']['acc']:>10.4f} "
                     f"{results['mlp_tuned']['f1']:>10.4f} {delta:>+8.4f}")

    lines.append("")

    # Per-class reports for tuned models
    for model_key in ["rf_tuned", "mlp_tuned"]:
        if model_key in results:
            label = model_key.replace("_", " ").title()
            lines.append(f"\nPer-class report — {label}:")
            report = classification_report(
                y, results[model_key]["yp"],
                labels=C.CONDITIONS, zero_division=0)
            lines.append(report)

    # Best params
    for model_key in ["rf_tuned", "mlp_tuned"]:
        if model_key in results:
            label = model_key.replace("_tuned", "").upper()
            lines.append(f"\nBest {label} params:")
            for k, v in results[model_key]["params"].items():
                lines.append(f"  {k}: {v}")

    # CNN results if available
    if "cnn" in studies and studies["cnn"] is not None:
        bp_cnn = studies["cnn"].best_params
        with open(OUT / "cnn_best_params.json", "w") as f:
            json.dump(bp_cnn, f, indent=2, default=str)
        lines.append(f"\nBest CNN params (hold-out macro-F1 = {studies['cnn'].best_value:.4f}):")
        for k, v in bp_cnn.items():
            lines.append(f"  {k}: {v}")

    lines.append("")
    lines.append("CAVEAT: n=1 biological replicate, field-grouped CV.")

    report_text = "\n".join(lines)
    (OUT / "tuning_report.txt").write_text(report_text, encoding="utf-8")
    print("\n" + report_text)

    # ---- Plots ----
    _plot_baseline_vs_tuned(results, studies)
    _plot_per_class_improvement(results, y)
    _plot_optimization_history(studies)

    return results


def _plot_baseline_vs_tuned(results, studies):
    """Bar chart comparing baseline vs tuned performance."""
    models = []
    accs_base, accs_tuned = [], []
    f1s_base, f1s_tuned = [], []

    for name in ["rf", "mlp"]:
        bk = f"{name}_baseline"
        tk = f"{name}_tuned"
        if bk in results and tk in results:
            models.append(name.upper())
            accs_base.append(results[bk]["acc"])
            accs_tuned.append(results[tk]["acc"])
            f1s_base.append(results[bk]["f1"])
            f1s_tuned.append(results[tk]["f1"])

    if not models:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    x = np.arange(len(models))
    w = 0.35

    # Accuracy
    ax = axes[0]
    b1 = ax.bar(x - w / 2, accs_base, w, label="Baseline", color="#90CAF9")
    b2 = ax.bar(x + w / 2, accs_tuned, w, label="Optuna Tuned", color="#2196F3")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=12)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_title("5-Class Accuracy", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                    f"{h:.3f}", ha="center", fontsize=9)

    # Macro-F1
    ax = axes[1]
    b1 = ax.bar(x - w / 2, f1s_base, w, label="Baseline", color="#A5D6A7")
    b2 = ax.bar(x + w / 2, f1s_tuned, w, label="Optuna Tuned", color="#4CAF50")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=12)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Macro-F1", fontsize=11)
    ax.set_title("5-Class Macro-F1", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                    f"{h:.3f}", ha="center", fontsize=9)

    fig.suptitle("Optuna Hyperparameter Tuning: Baseline vs Tuned (Field-Grouped CV)",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "tuned_vs_baseline.png", dpi=600, bbox_inches="tight")
    plt.close()


def _plot_per_class_improvement(results, y):
    """Show per-class F1 changes between baseline and tuned for RF."""
    if "rf_tuned" not in results:
        return

    yp_base = results["rf_baseline"]["yp"]
    yp_tuned = results["rf_tuned"]["yp"]

    from sklearn.metrics import f1_score as f1
    conditions = C.CONDITIONS

    f1_base_per = []
    f1_tuned_per = []
    for cond in conditions:
        mask = (y == cond)
        f1_base_per.append(f1(y[mask] == cond, yp_base[mask] == cond, zero_division=0))
        f1_tuned_per.append(f1(y[mask] == cond, yp_tuned[mask] == cond, zero_division=0))

    # More robust: use classification_report with output_dict
    from sklearn.metrics import classification_report as cr
    rep_base = cr(y, yp_base, labels=conditions, output_dict=True, zero_division=0)
    rep_tuned = cr(y, yp_tuned, labels=conditions, output_dict=True, zero_division=0)

    f1_base_per = [rep_base[c]["f1-score"] for c in conditions]
    f1_tuned_per = [rep_tuned[c]["f1-score"] for c in conditions]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(conditions))
    w = 0.35
    b1 = ax.bar(x - w / 2, f1_base_per, w, label="RF Baseline", color="#FFAB91")
    b2 = ax.bar(x + w / 2, f1_tuned_per, w, label="RF Tuned", color="#FF5722")
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1-Score", fontsize=11)
    ax.set_title("Per-Class F1: RF Baseline vs Optuna Tuned", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    # Annotate deltas
    for i in range(len(conditions)):
        delta = f1_tuned_per[i] - f1_base_per[i]
        color = "#2E7D32" if delta >= 0 else "#C62828"
        ax.text(x[i], max(f1_base_per[i], f1_tuned_per[i]) + 0.03,
                f"{delta:+.3f}", ha="center", fontsize=9, color=color, fontweight="bold")

    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                    f"{h:.2f}", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT / "per_class_improvement.png", dpi=600, bbox_inches="tight")
    plt.close()


def _plot_optimization_history(studies):
    """Plot Optuna optimization convergence for each model."""
    valid_studies = {k: v for k, v in studies.items() if v is not None}
    if not valid_studies:
        return

    n = len(valid_studies)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (name, study) in zip(axes, valid_studies.items()):
        trials = study.trials
        values = [t.value for t in trials if t.value is not None]
        best_so_far = np.maximum.accumulate(values)

        ax.plot(range(1, len(values) + 1), values, "o", alpha=0.3,
                markersize=3, color="#90CAF9", label="Trial value")
        ax.plot(range(1, len(best_so_far) + 1), best_so_far, "-",
                linewidth=2, color="#1565C0", label="Best so far")
        ax.set_xlabel("Trial", fontsize=11)
        ax.set_ylabel("Macro-F1", fontsize=11)
        ax.set_title(f"{name.upper()} Optimization", fontsize=12, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    fig.suptitle("Optuna Bayesian Optimization History",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "optuna_optimization_history.png", dpi=600, bbox_inches="tight")
    plt.close()


# ======================================================================
# MAIN
# ======================================================================
def main():
    OUT.mkdir(parents=True, exist_ok=True)

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["rf", "mlp", "cnn", "all"], default="all",
                    help="Which model to tune")
    ap.add_argument("--trials", type=int, default=100,
                    help="Number of Optuna trials per model")
    args = ap.parse_args()

    df, feats, groups = load_data()
    X = StandardScaler().fit_transform(df[feats])
    y = df["condition"].values

    print(f"Loaded: {len(df)} cells, {len(feats)} features")
    print(f"Conditions: {np.unique(y).tolist()}")
    print(f"Trials per model: {args.trials}")

    studies = {}

    # Tune RF
    if args.model in ("rf", "all"):
        studies["rf"] = tune_rf(X, y, groups, n_trials=args.trials)

    # Tune MLP
    if args.model in ("mlp", "all"):
        studies["mlp"] = tune_mlp(X, y, groups, n_trials=args.trials)

    # Tune CNN
    if args.model in ("cnn", "all"):
        cnn_trials = max(30, args.trials // 2)  # fewer trials for CNN (slower)
        studies["cnn"] = tune_cnn(n_trials=cnn_trials)

    # Evaluate and report
    results = evaluate_and_report(df, feats, groups, studies)

    print(f"\n{'=' * 60}")
    print("DONE — All tuning outputs in:", OUT)
    print("=" * 60)


if __name__ == "__main__":
    main()
