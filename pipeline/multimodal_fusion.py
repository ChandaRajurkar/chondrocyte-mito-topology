"""
Multi-Modal Fusion Architecture & Modality Ablation Study.

Evaluates single-cell phenotypic classification across distinct feature modalities:
  - Modality 1: Mitochondrial morphometry & network features
  - Modality 2: Graph topology features (small-world, efficiency, degree)
  - Modality 3: Spatial mito-nucleus relationship features
  - Modality 4: Nuclear morphometry & chromatin texture
  - Modality 5: Whole-cell morphometry & DIC texture

Performs an exhaustive ablation study to quantify:
  1. Individual modality predictive power
  2. Incremental gain of graph & spatial features over classical morphometry
  3. Feature modality synergy under multi-modal fusion

Outputs (under output/multimodal/):
  - ablation_summary.csv
  - modality_performance_bar.png
  - fusion_confusion_matrix.png
  - multimodal_report.txt
"""
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

from . import config as C

warnings.filterwarnings("ignore")

OUT = C.OUTPUT / "multimodal"


def get_feature_groups(df):
    """Categorize dataframe columns into biological/topological feature modalities."""
    cols = [c for c in df.columns if c not in ["condition", "group", "field", "cell_id"] + C.META_COLS]
    
    groups = {
        "Mito_Morphology": [c for c in cols if c.startswith("mito_")],
        "Graph_Topology": [c for c in cols if c.startswith("graph_")],
        "Spatial_MitoNuc": [c for c in cols if c.startswith("spatial_")],
        "Nuclear_Features": [c for c in cols if c.startswith("nuc_")],
        "Cell_Morphology": [c for c in cols if c.startswith("cell_")],
    }
    
    # Combined modalities
    groups["Mito_All"] = groups["Mito_Morphology"] + groups["Graph_Topology"] + groups["Spatial_MitoNuc"]
    groups["Classical_All"] = groups["Mito_Morphology"] + groups["Nuclear_Features"] + groups["Cell_Morphology"]
    groups["All_Modalities_Fused"] = cols
    
    return groups


def run_ablation(df):
    """Run GroupKFold cross-validation across all feature modalities."""
    groups_map = get_feature_groups(df)
    
    y_str = df["condition"].values
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y = le.fit_transform(y_str)
    
    field_groups = df["field"].values
    gkf = GroupKFold(n_splits=min(5, len(set(field_groups))))
    
    results = []
    confusion_matrices = {}
    
    for mod_name, feat_cols in groups_map.items():
        if not feat_cols:
            continue
            
        X = df[feat_cols].fillna(0).values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 1. Random Forest Classifier
        rf_preds, rf_trues = [], []
        for train_idx, test_idx in gkf.split(X_scaled, y, field_groups):
            clf = RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=42)
            clf.fit(X_scaled[train_idx], y[train_idx])
            rf_preds.extend(clf.predict(X_scaled[test_idx]))
            rf_trues.extend(y[test_idx])
            
        rf_preds_str = le.inverse_transform(rf_preds)
        rf_trues_str = le.inverse_transform(rf_trues)
        rf_acc = accuracy_score(rf_trues_str, rf_preds_str)
        rf_macro_f1 = f1_score(rf_trues_str, rf_preds_str, average="macro")
        
        # 2. Multi-Layer Perceptron (Fusion Network)
        mlp_preds, mlp_trues = [], []
        for train_idx, test_idx in gkf.split(X_scaled, y, field_groups):
            mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42, early_stopping=False)
            mlp.fit(X_scaled[train_idx], y[train_idx])
            mlp_preds.extend(mlp.predict(X_scaled[test_idx]))
            mlp_trues.extend(y[test_idx])
            
        mlp_preds_str = le.inverse_transform(mlp_preds)
        mlp_trues_str = le.inverse_transform(mlp_trues)
        mlp_acc = accuracy_score(mlp_trues_str, mlp_preds_str)
        mlp_macro_f1 = f1_score(mlp_trues_str, mlp_preds_str, average="macro")
        
        results.append({
            "modality": mod_name,
            "n_features": len(feat_cols),
            "rf_accuracy": rf_acc,
            "rf_macro_f1": rf_macro_f1,
            "mlp_accuracy": mlp_acc,
            "mlp_macro_f1": mlp_macro_f1
        })
        
        confusion_matrices[mod_name] = {
            "rf_cm": confusion_matrix(rf_trues_str, rf_preds_str, labels=C.CONDITIONS),
            "mlp_cm": confusion_matrix(mlp_trues_str, mlp_preds_str, labels=C.CONDITIONS)
        }
        
    return pd.DataFrame(results), confusion_matrices


def plot_ablation(res_df, confusion_matrices):
    """Plot modality performance comparison and fusion confusion matrix."""
    OUT.mkdir(parents=True, exist_ok=True)
    
    # 1. Bar Chart of Accuracies across Modalities
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(res_df))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, res_df["rf_accuracy"], width, label="Random Forest", color="#2196F3")
    bars2 = ax.bar(x + width/2, res_df["mlp_accuracy"], width, label="MLP Fusion Net", color="#4CAF50")
    
    ax.set_ylabel("Field-Grouped Accuracy", fontsize=12)
    ax.set_title("Multi-Modal Feature Ablation Study (5-Class)", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(res_df["modality"], rotation=30, ha="right", fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    
    for bar in bars1 + bars2:
        h = bar.get_height()
        ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
                    
    plt.tight_layout()
    fig.savefig(OUT / "modality_performance_bar.png", dpi=200, bbox_inches="tight")
    plt.close()
    
    # 2. Confusion Matrix of Fused Model
    fused_cm = confusion_matrices["All_Modalities_Fused"]["rf_cm"]
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(fused_cm, cmap="Blues")
    
    ax.set_xticks(range(len(C.CONDITIONS)))
    ax.set_xticklabels(C.CONDITIONS, rotation=45, ha="right")
    ax.set_yticks(range(len(C.CONDITIONS)))
    ax.set_yticklabels(C.CONDITIONS)
    
    for i in range(len(C.CONDITIONS)):
        for j in range(len(C.CONDITIONS)):
            ax.text(j, i, str(fused_cm[i, j]), ha="center", va="center",
                    color="white" if fused_cm[i, j] > fused_cm.max() / 2 else "black")
                    
    ax.set_title("All Modalities Fused (RF Confusion Matrix)", fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    fig.savefig(OUT / "fusion_confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = C.resolve_data(C.FEATURE_DIR / "single_cell_features.csv", "single_cell_features.csv")
    
    if not csv_path.exists():
        print(f"[error] Feature CSV not found: {csv_path}")
        return
        
    df = pd.read_csv(csv_path)
    print(f"Loaded dataset: {len(df)} cells, {df.shape[1]} columns")
    
    res_df, cms = run_ablation(df)
    res_df.to_csv(OUT / "ablation_summary.csv", index=False)
    print(f"[saved] {OUT / 'ablation_summary.csv'}\n")
    print(res_df.to_string(index=False))
    
    plot_ablation(res_df, cms)
    print(f"\n[saved] Visualizations to {OUT}/")
    
    # Save text report
    with open(OUT / "multimodal_report.txt", "w") as f:
        f.write("Multi-Modal Feature Ablation Study Report\n")
        f.write("=" * 60 + "\n\n")
        f.write(res_df.to_string(index=False))
        f.write("\n\nCAVEAT: Evaluated on n=1 biological replicate under field-grouped CV.\n")
    print(f"[saved] {OUT / 'multimodal_report.txt'}")


if __name__ == "__main__":
    main()
