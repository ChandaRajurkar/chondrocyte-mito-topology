"""
Analysis & modelling on the single-cell feature table.

Run after run_pipeline:
    python -m pipeline.analyze

Produces (under output/analysis/):
    condition_means.csv          per-condition mean +- SEM of every feature
    effect_sizes.csv             Cohen's d vs DMSO for each condition/feature
    umap_cells.png               2D embedding coloured by condition
    pca_cells.png                PCA scatter + loadings
    feature_importance.csv/.png  RandomForest importances (5-class)
    confusion_matrix.png         cross-validated classifier performance
    classification_report.txt    precision/recall + the n=1 caveat

SCIENTIFIC CAVEAT baked into the report:
  n = 1 biological replicate. Cross-validation here is across single
  CELLS, which measures cell-to-cell separability, NOT generalisation
  to new biological samples. Any classifier accuracy is descriptive of
  THIS dish only. For a publishable claim you need >=3 biological
  replicates and replicate-level (grouped) validation.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix

from . import config as C

ID_COLS = ["condition", "group", "field", "cell_id"]


def load():
    df = pd.read_csv(C.resolve_data(C.FEATURE_DIR / "single_cell_features.csv", "single_cell_features.csv"))
    feat_cols = [c for c in df.columns if c not in ID_COLS + C.META_COLS]
    df[feat_cols] = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    # drop columns that are entirely NaN or constant
    keep = [c for c in feat_cols if df[c].notna().sum() > 0 and df[c].nunique() > 1]
    return df, keep


def condition_stats(df, feats):
    g = df.groupby("condition")[feats]
    mean = g.mean()
    sem = g.sem()
    out = mean.copy()
    out.columns = [f"{c}_mean" for c in out.columns]
    for c in feats:
        out[f"{c}_sem"] = sem[c]
    out.to_csv(C.ANALYSIS_DIR / "condition_means.csv")

    # Cohen's d vs DMSO
    rows = []
    ctrl = df[df.condition == "DMSO"]
    for cond in [c for c in C.CONDITIONS if c != "DMSO"]:
        sub = df[df.condition == cond]
        for f in feats:
            a, b = sub[f].dropna(), ctrl[f].dropna()
            if len(a) < 2 or len(b) < 2:
                continue
            psd = np.sqrt(((len(a) - 1) * a.std() ** 2 + (len(b) - 1) * b.std() ** 2)
                          / (len(a) + len(b) - 2))
            d = (a.mean() - b.mean()) / psd if psd > 0 else np.nan
            rows.append({"condition": cond, "feature": f, "cohens_d": d,
                         "mean_cond": a.mean(), "mean_dmso": b.mean()})
    es = pd.DataFrame(rows).sort_values("cohens_d", key=abs, ascending=False)
    es.to_csv(C.ANALYSIS_DIR / "effect_sizes.csv", index=False)
    return es


def embed(df, feats):
    X = StandardScaler().fit_transform(df[feats].fillna(df[feats].median()))
    # PCA
    pca = PCA(n_components=2).fit(X)
    pc = pca.transform(X)
    _scatter(pc, df.condition, "PCA",
             f"PC1 ({pca.explained_variance_ratio_[0]*100:.0f}%)",
             f"PC2 ({pca.explained_variance_ratio_[1]*100:.0f}%)",
             C.ANALYSIS_DIR / "pca_cells.png")
    # UMAP if available, else skip gracefully
    try:
        import umap
        emb = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(X)
        _scatter(emb, df.condition, "UMAP of single cells", "UMAP-1", "UMAP-2",
                 C.ANALYSIS_DIR / "umap_cells.png")
    except Exception as e:
        print(f"[umap] skipped ({e}); PCA saved instead")


def _scatter(xy, labels, title, xl, yl, path):
    plt.figure(figsize=(6, 5))
    for cond in C.CONDITIONS:
        m = labels.values == cond
        if m.any():
            plt.scatter(xy[m, 0], xy[m, 1], s=12, alpha=0.6, label=cond)
    plt.title(title); plt.xlabel(xl); plt.ylabel(yl)
    plt.legend(markerscale=2, fontsize=8); plt.tight_layout()
    plt.savefig(path, dpi=150); plt.close()


def classify(df, feats):
    X = df[feats].fillna(df[feats].median()).values
    y = df["condition"].values
    Xs = StandardScaler().fit_transform(X)
    clf = RandomForestClassifier(n_estimators=400, random_state=0,
                                 class_weight="balanced", n_jobs=-1)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    yp = cross_val_predict(clf, Xs, y, cv=cv, n_jobs=-1)

    rep = classification_report(y, yp, labels=C.CONDITIONS, zero_division=0)
    caveat = (
        "\n\n*** n = 1 BIOLOGICAL REPLICATE ***\n"
        "This cross-validation splits across single CELLS from one dish.\n"
        "It measures cell-to-cell separability, NOT generalisation to new\n"
        "biological samples. Do NOT report this accuracy as a predictive\n"
        "model in a paper without >=3 biological replicates and grouped\n"
        "(replicate-level) cross-validation.\n")
    (C.ANALYSIS_DIR / "classification_report.txt").write_text(rep + caveat)
    print(rep)

    cm = confusion_matrix(y, yp, labels=C.CONDITIONS, normalize="true")
    plt.figure(figsize=(5.5, 5))
    plt.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    plt.xticks(range(5), C.CONDITIONS, rotation=45); plt.yticks(range(5), C.CONDITIONS)
    for i in range(5):
        for j in range(5):
            plt.text(j, i, f"{cm[i,j]:.2f}", ha="center", va="center",
                     color="white" if cm[i, j] > 0.5 else "black")
    plt.ylabel("True"); plt.xlabel("Predicted")
    plt.title("Confusion matrix (cell-level CV)"); plt.colorbar(fraction=0.046)
    plt.tight_layout(); plt.savefig(C.ANALYSIS_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    clf.fit(Xs, y)
    imp = (pd.DataFrame({"feature": feats, "importance": clf.feature_importances_})
           .sort_values("importance", ascending=False))
    imp.to_csv(C.ANALYSIS_DIR / "feature_importance.csv", index=False)
    plt.figure(figsize=(7, 6))
    top = imp.head(20)[::-1]
    plt.barh(top.feature, top.importance)
    plt.title("Top 20 features (RandomForest, 5-class)")
    plt.tight_layout(); plt.savefig(C.ANALYSIS_DIR / "feature_importance.png", dpi=150)
    plt.close()
    return imp


def main():
    C.ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    df, feats = load()
    print(f"{len(df)} cells, {len(feats)} usable features")
    es = condition_stats(df, feats)
    print("\nTop discriminating features (|Cohen's d| vs DMSO):")
    print(es.head(12).to_string(index=False))
    embed(df, feats)
    imp = classify(df, feats)
    print("\nTop classifier features:")
    print(imp.head(12).to_string(index=False))
    print(f"\nAll analysis outputs in {C.ANALYSIS_DIR}")


if __name__ == "__main__":
    main()
