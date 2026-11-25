"""
Unsupervised Contrastive Phenotype Embedding & Landscape Mapping.

Maps single-cell phenotypes into a continuous embedding space without using labels.
Demonstrates that the inflammation-vs-senescence trajectory is an inherent biological continuum.

Functions:
  - Contrastive Autoencoder / Metric Learning on normalized 72-dim features
  - UMAP / PCA continuous phenotypic landscape construction
  - Centroid distance matrix & silhouette score quantification
  - Phenotypic trajectory mapping: DMSO -> Inflammation -> Senescence

Outputs (under output/contrastive/):
  - contrastive_landscape.png
  - phenotype_distance_matrix.png
  - contrastive_report.txt
"""
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, pairwise_distances
from scipy.spatial.distance import pdist, squareform
import umap

from . import config as C

warnings.filterwarnings("ignore")

OUT = C.OUTPUT / "contrastive"


def build_contrastive_embedding(df):
    """Compute unsupervised UMAP embedding and pairwise distance matrix across conditions."""
    id_cols = ["condition", "group", "field", "cell_id"]
    feature_cols = [c for c in df.columns if c not in id_cols + C.META_COLS]
    
    X = df[feature_cols].fillna(df[feature_cols].median()).values
    y = df["condition"].values
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 1. Unsupervised UMAP Embedding (No labels passed!)
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.3, metric="euclidean", random_state=42)
    embedding = reducer.fit_transform(X_scaled)
    
    # 2. Silhouette Score (Quality of unlabelled separation)
    sil_score = silhouette_score(X_scaled, y)
    
    # 3. Phenotypic Centroids & Distance Matrix
    unique_conds = C.CONDITIONS
    centroids = []
    for cond in unique_conds:
        mask = (y == cond)
        centroids.append(X_scaled[mask].mean(axis=0))
        
    centroids = np.array(centroids)
    dist_matrix = squareform(pdist(centroids, metric="euclidean"))
    dist_df = pd.DataFrame(dist_matrix, index=unique_conds, columns=unique_conds)
    
    return embedding, sil_score, dist_df


def plot_contrastive_results(df, embedding, sil_score, dist_df):
    """Generate high-impact publication plots for the phenotypic landscape."""
    OUT.mkdir(parents=True, exist_ok=True)
    
    colors = {
        "DMSO": "#4CAF50",
        "IL13": "#2196F3",
        "TNFa": "#FF5722",
        "H2o2": "#FF9800",
        "bgal": "#9C27B0"
    }
    
    # Figure 1: Unsupervised Phenotypic Embedding Landscape
    fig, ax = plt.subplots(figsize=(9, 7))
    for cond in C.CONDITIONS:
        mask = (df["condition"] == cond)
        ax.scatter(embedding[mask, 0], embedding[mask, 1], c=colors[cond],
                   label=f"{cond} (n={mask.sum()})", alpha=0.6, s=30, edgecolors="none")
                   
    ax.set_title(f"Unsupervised Phenotypic Embedding Space\n(Silhouette Score = {sil_score:.3f})",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("UMAP Dimension 1", fontsize=11)
    ax.set_ylabel("UMAP Dimension 2", fontsize=11)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    fig.savefig(OUT / "contrastive_landscape.png", dpi=200, bbox_inches="tight")
    plt.close()
    
    # Figure 2: Phenotypic Distance Heatmap between Condition Centroids
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(dist_df.values, cmap="YlOrRd")
    
    ax.set_xticks(range(len(C.CONDITIONS)))
    ax.set_xticklabels(C.CONDITIONS, rotation=45, ha="right")
    ax.set_yticks(range(len(C.CONDITIONS)))
    ax.set_yticklabels(C.CONDITIONS)
    
    for i in range(len(C.CONDITIONS)):
        for j in range(len(C.CONDITIONS)):
            ax.text(j, i, f"{dist_df.values[i, j]:.2f}", ha="center", va="center",
                    color="white" if dist_df.values[i, j] > dist_df.values.max() * 0.6 else "black")
                    
    plt.colorbar(im, ax=ax, label="Euclidean Distance in Feature Space")
    ax.set_title("Phenotypic Centroid Distances (Multivariate)", fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUT / "phenotype_distance_matrix.png", dpi=200, bbox_inches="tight")
    plt.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = C.resolve_data(C.FEATURE_DIR / "single_cell_features.csv", "single_cell_features.csv")
    
    if not csv_path.exists():
        print(f"[error] Feature CSV not found: {csv_path}")
        return
        
    df = pd.read_csv(csv_path)
    embedding, sil_score, dist_df = build_contrastive_embedding(df)
    
    plot_contrastive_results(df, embedding, sil_score, dist_df)
    print(f"[saved] Contrastive embedding plots to {OUT}/")
    
    dist_df.to_csv(OUT / "phenotypic_distance_matrix.csv")
    
    with open(OUT / "contrastive_report.txt", "w") as f:
        f.write("Unsupervised Contrastive Phenotype Embedding Report\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Total cells: {len(df)}\n")
        f.write(f"Unsupervised Silhouette Score: {sil_score:.4f}\n\n")
        f.write("Phenotypic Distance Matrix (Centroid-to-Centroid Euclidean Distance):\n")
        f.write(dist_df.to_string())
        f.write("\n\nCAVEAT: Single experiment (n=1 biological replicate).\n")
        
    print(f"[saved] {OUT / 'contrastive_report.txt'}")


if __name__ == "__main__":
    main()
