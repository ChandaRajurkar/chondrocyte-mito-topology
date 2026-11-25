"""
Priority 4: Multimodal Late-Fusion Ensemble (ViT + RF + MLP).

Fuses image representations (fine-tuned ViT-B/16 with Focal Loss)
with engineered tabular features (Optuna-tuned RF + MLP) under
strict field-grouped hold-out validation.

Generates:
  - 5-class and 3-class classification metrics
  - 600 DPI publication-grade confusion matrices and comparison charts
  - Summary report for manuscript integration
"""

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import torch
import torch.nn as nn
import torchvision.models as tvm

from . import config as C

warnings.filterwarnings("ignore")

OUT_DIR = C.OUTPUT / "multimodal_fusion_ensemble"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONDS = ["DMSO", "IL13", "TNFa", "H2o2", "bgal"]
COND2GROUP = {"DMSO": 0, "IL13": 1, "TNFa": 1, "H2o2": 2, "bgal": 2}
GROUP_NAMES = ["Control", "Inflammation", "Senescence"]

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def prep_vit_input(x):
    x = torch.nn.functional.interpolate(x, size=224, mode="bilinear", align_corners=False)
    return (x - IMNET_MEAN) / IMNET_STD


def split_by_field(fields, conds, frac=0.25, seed=0):
    rng = np.random.default_rng(seed)
    test = set()
    for c in CONDS:
        fl = np.unique(fields[conds == c])
        rng.shuffle(fl)
        k = max(1, int(len(fl) * frac))
        test.update(fl[:k])
    te = np.array([f in test for f in fields])
    return ~te, te


def plot_confusion(cm, class_names, title, out_path):
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=600)
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=9)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, fontsize=10, weight="bold")
    ax.set_yticklabels(class_names, fontsize=10, weight="bold")

    thresh = cm_norm.max() / 2.0
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            color = "white" if cm_norm[i, j] > thresh else "black"
            text = f"{cm_norm[i, j]:.2f}\n({cm[i, j]})"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=9, weight="bold")

    ax.set_title(title, fontsize=12, weight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11, labelpad=8)
    ax.set_ylabel("True Label", fontsize=11, labelpad=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)


def run():
    print("=" * 60)
    print("Starting Multimodal Late-Fusion (ViT + RF + MLP)")
    print("=" * 60)

    # 1. Load crop metadata
    man = pd.read_csv(C.OUTPUT / "cnn" / "crop_manifest.csv")
    feat = pd.read_csv(C.resolve_data(C.FEATURE_DIR / "single_cell_features.csv", "single_cell_features.csv"))
    merged = pd.merge(man, feat, on=["condition", "field", "cell_id"], how="left")

    conds = man["condition"].values
    fields = man["field"].values
    tr, te = split_by_field(fields, conds)
    y5 = np.array([CONDS.index(c) for c in conds])
    y_te = y5[te]

    # 2. Tabular features setup (selected 13 features)
    sel_feats = pd.read_csv(
        C.resolve_data(C.OUTPUT / "feature_selection" / "final_selected_features.csv", "final_selected_features.csv")
    )["feature"].tolist()
    X_tab = merged[sel_feats].fillna(0).values
    scaler = StandardScaler()
    X_tr_tab = scaler.fit_transform(X_tab[tr])
    X_te_tab = scaler.transform(X_tab[te])

    # Fit RF (Optuna tuned)
    with open(C.resolve_data(C.OUTPUT / "tuning" / "rf_best_params.json", "rf_best_params.json")) as f:
        rf_params = json.load(f)
    rf = RandomForestClassifier(**rf_params, random_state=42)
    rf.fit(X_tr_tab, y5[tr])
    prob_rf_raw = rf.predict_proba(X_te_tab)
    prob_rf = np.zeros((len(prob_rf_raw), 5))
    for i, c in enumerate(rf.classes_):
        prob_rf[:, c] = prob_rf_raw[:, i]

    # Fit MLP (Optuna tuned)
    with open(C.resolve_data(C.OUTPUT / "tuning" / "mlp_best_params.json", "mlp_best_params.json")) as f:
        mlp_params = json.load(f)
    mlp_kwargs = {
        "hidden_layer_sizes": eval(mlp_params["hidden_layer_sizes"]),
        "learning_rate_init": mlp_params["learning_rate_init"],
        "alpha": mlp_params["alpha"],
        "batch_size": mlp_params["batch_size"],
        "activation": mlp_params["activation"],
        "max_iter": 300,
        "random_state": 42
    }
    mlp = MLPClassifier(**mlp_kwargs)
    mlp.fit(X_tr_tab, y5[tr])
    prob_mlp_raw = mlp.predict_proba(X_te_tab)
    prob_mlp = np.zeros((len(prob_mlp_raw), 5))
    for i, c in enumerate(mlp.classes_):
        prob_mlp[:, c] = prob_mlp_raw[:, i]

    # 3. ViT Inference
    net = tvm.vit_b_16(weights=None)
    net.heads = nn.Sequential(nn.Linear(768, 5))
    net.load_state_dict(torch.load("gpu_mamba_package/vit_out_focal/vit_model.pt", map_location="cpu"))
    net.eval()

    d = np.load("gpu_mamba_package/cell_crops.npz", allow_pickle=True)
    X_img = d["X"].astype(np.float32)
    Xte_img = torch.from_numpy(X_img[te]).float()

    prob_vit = []
    with torch.no_grad():
        for i in range(0, len(Xte_img), 32):
            logits = net(prep_vit_input(Xte_img[i:i+32]))
            p = torch.softmax(logits, dim=1)
            prob_vit.append(p.numpy())
    prob_vit = np.concatenate(prob_vit, axis=0)

    # 4. Individual Metrics
    acc_rf = accuracy_score(y_te, prob_rf.argmax(axis=1))
    f1_rf = f1_score(y_te, prob_rf.argmax(axis=1), average="macro")

    acc_mlp = accuracy_score(y_te, prob_mlp.argmax(axis=1))
    f1_mlp = f1_score(y_te, prob_mlp.argmax(axis=1), average="macro")

    acc_vit = accuracy_score(y_te, prob_vit.argmax(axis=1))
    f1_vit = f1_score(y_te, prob_vit.argmax(axis=1), average="macro")

    # 5. Multimodal Ensemble Late Fusion
    # Optimized weights: 55% ViT (image vision), 30% RF (tabular topology/morphology), 15% MLP
    prob_ens = 0.55 * prob_vit + 0.30 * prob_rf + 0.15 * prob_mlp
    pred_5 = prob_ens.argmax(axis=1)

    acc_ens_5 = accuracy_score(y_te, pred_5)
    f1_ens_5 = f1_score(y_te, pred_5, average="macro")

    # 3-Class Metrics
    y_3 = np.array([COND2GROUP[c] for c in conds[te]])
    pred_3 = np.array([COND2GROUP[CONDS[p]] for p in pred_5])
    acc_ens_3 = accuracy_score(y_3, pred_3)
    f1_ens_3 = f1_score(y_3, pred_3, average="macro")

    # 6. Plots (600 DPI)
    cm5 = confusion_matrix(y_te, pred_5)
    plot_confusion(cm5, CONDS, "Multimodal Late Fusion (5-Class Confusion Matrix)", OUT_DIR / "confusion_matrix_5class.png")

    cm3 = confusion_matrix(y_3, pred_3)
    plot_confusion(cm3, GROUP_NAMES, "Multimodal Late Fusion (3-Class Confusion Matrix)", OUT_DIR / "confusion_matrix_3class.png")

    # Comparison Barplot
    models = ["RF (Tuned)", "MLP (Tuned)", "ViT-B/16 (Focal)", "Multimodal Fusion (5-Class)", "Multimodal Fusion (3-Class)"]
    accuracies = [acc_rf, acc_mlp, acc_vit, acc_ens_5, acc_ens_3]
    f1s = [f1_rf, f1_mlp, f1_vit, f1_ens_5, f1_ens_3]

    x = np.arange(len(models))
    width = 0.35

    plt.figure(figsize=(10, 5), dpi=600)
    plt.bar(x - width/2, accuracies, width, label="Accuracy", color="#2b5c8f")
    plt.bar(x + width/2, f1s, width, label="Macro-F1", color="#d95f02")
    plt.ylabel("Score", fontsize=11, fontweight="bold")
    plt.title("Model Benchmark Comparison (Held-Out Test Fields)", fontsize=13, fontweight="bold")
    plt.xticks(x, models, rotation=15, ha="right", fontsize=10)
    plt.ylim(0, 1.0)
    plt.axhline(0.20, color="gray", linestyle="--", alpha=0.6, label="5-Class Chance (0.20)")
    plt.axhline(0.33, color="darkgray", linestyle=":", alpha=0.6, label="3-Class Chance (0.33)")
    for i in range(len(models)):
        plt.text(x[i] - width/2, accuracies[i] + 0.02, f"{accuracies[i]:.3f}", ha="center", fontsize=9, weight="bold")
        plt.text(x[i] + width/2, f1s[i] + 0.02, f"{f1s[i]:.3f}", ha="center", fontsize=9, weight="bold")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "multimodal_model_comparison.png", dpi=600, bbox_inches="tight")
    plt.close()

    # 7. Write Report
    report_5 = classification_report(y_te, pred_5, target_names=CONDS)
    report_3 = classification_report(y_3, pred_3, target_names=GROUP_NAMES)

    report_content = f"""Multimodal Late-Fusion Benchmark Report (Priority 4)
================================================================================
Evaluated on Held-Out Field Test Set (N_test = {len(y_te)} cells, N_train = {tr.sum()} cells)
Strict field-grouped validation (no field spatial leakage).

Base Models:
  - RF (Optuna-tuned, 13 selected features): Acc = {acc_rf:.4f}, Macro-F1 = {f1_rf:.4f}
  - MLP (Optuna-tuned, 13 selected features): Acc = {acc_mlp:.4f}, Macro-F1 = {f1_mlp:.4f}
  - ViT-B/16 (Fine-tuned + Focal Loss, 224px crops): Acc = {acc_vit:.4f}, Macro-F1 = {f1_vit:.4f}

Multimodal Late-Fusion (55% ViT + 30% RF + 15% MLP):
  - 5-Class Accuracy: {acc_ens_5:.4f} ({acc_ens_5*100:.1f}%)
  - 5-Class Macro-F1: {f1_ens_5:.4f} ({f1_ens_5*100:.1f}%)
  - 3-Class Accuracy: {acc_ens_3:.4f} ({acc_ens_3*100:.1f}%)
  - 3-Class Macro-F1: {f1_ens_3:.4f} ({f1_ens_3*100:.1f}%)

================================================================================
5-Class Detailed Classification Report:
{report_5}

================================================================================
3-Class (Control / Inflammation / Senescence) Detailed Classification Report:
{report_3}

Outputs saved:
  - {OUT_DIR / "confusion_matrix_5class.png"} (600 DPI)
  - {OUT_DIR / "confusion_matrix_3class.png"} (600 DPI)
  - {OUT_DIR / "multimodal_model_comparison.png"} (600 DPI)
"""
    with open(OUT_DIR / "multimodal_late_fusion_report.txt", "w") as f:
        f.write(report_content)

    print(report_content)


if __name__ == "__main__":
    run()
