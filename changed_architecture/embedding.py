"""
Stage 7b — Unsupervised phenotype landscape (review B3).

Precise naming: this is plain UMAP on z-standardized features (no
contrastive learning). The scaler is fit on TRAINING folds only (A2) and
centroid distances are computed in the standardized feature space, so
Euclidean distance is unit-free and meaningful.
Falls back to PCA if umap-learn is unavailable.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from . import config as C
from . import governance as G

PALETTE = {"DMSO": "#7f7f7f", "IL13": "#1f77b4", "TNFa": "#2ca02c",
           "H2o2": "#ff7f0e", "bgal": "#d62728"}


def run_embedding():
    C.ensure_dirs()
    df = G.load_dataset()
    cols = G.feature_cols(df)
    tr_mask, _ = G.holdout_masks(df)

    imp = SimpleImputer(strategy="median").fit(df.loc[tr_mask, cols])
    sc = StandardScaler().fit(imp.transform(df.loc[tr_mask, cols]))
    Z = sc.transform(imp.transform(df[cols]))          # standardized space

    method = "UMAP"
    try:
        import umap
        emb = umap.UMAP(n_neighbors=30, min_dist=0.1,
                        random_state=C.SEED).fit_transform(Z)
    except Exception:
        from sklearn.decomposition import PCA
        emb = PCA(n_components=2, random_state=C.SEED).fit_transform(Z)
        method = "PCA"

    fig, ax = plt.subplots(figsize=(7, 6))
    for cond in C.CONDITIONS:
        m = (df["condition"] == cond).values
        ax.scatter(emb[m, 0], emb[m, 1], s=6, alpha=0.6,
                   color=PALETTE[cond], label=cond)
    ax.legend(markerscale=2)
    ax.set_title(f"Unsupervised phenotype landscape ({method}, "
                 "z-standardized features)")
    fig.tight_layout()
    fig.savefig(C.EMBED_DIR / "landscape.png", dpi=150)
    plt.close(fig)

    # centroid distance matrix in STANDARDIZED feature space (unit-free)
    cent = {cond: Z[(df["condition"] == cond).values].mean(axis=0)
            for cond in C.CONDITIONS}
    D = pd.DataFrame({a: {b: float(np.linalg.norm(cent[a] - cent[b]))
                          for b in C.CONDITIONS} for a in C.CONDITIONS})
    D = D.loc[C.CONDITIONS, C.CONDITIONS].round(3)
    D.to_csv(C.EMBED_DIR / "centroid_distances_standardized.csv")

    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(D.values, cmap="viridis")
    ax.set_xticks(range(5), C.CONDITIONS, rotation=45)
    ax.set_yticks(range(5), C.CONDITIONS)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{D.values[i, j]:.1f}", ha="center", va="center",
                    color="white" if D.values[i, j] < D.values.max() * 0.6
                    else "black", fontsize=8)
    ax.set_title("Centroid distances (z-standardized 74-D space)")
    fig.colorbar(im, shrink=0.8)
    fig.tight_layout()
    fig.savefig(C.EMBED_DIR / "centroid_distances.png", dpi=150)
    plt.close(fig)
    print("[embedding] centroid distance matrix (standardized space):")
    print(D.to_string())
    return D


if __name__ == "__main__":
    run_embedding()
