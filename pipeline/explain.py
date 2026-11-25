"""
(a) Explainability + figure-ready plots.

Run after run_pipeline:
    python -m pipeline.explain

Produces (under output/explain/):
    violin_<feature>.png        per-feature distributions across 5 conditions
                                with Kruskal-Wallis p + Dunn vs DMSO stars
    violin_panel_top.png        multi-panel of the most discriminating features
    shap_summary.png            SHAP beeswarm (which features drive each class)
    shap_bar.png                mean |SHAP| per feature (global importance)
    shap_<condition>_bar.png    per-class SHAP importance
    stats_kruskal_dunn.csv      full non-parametric stats table

These are descriptive single-cell statistics (n=1 biological replicate):
the violins show cell-to-cell distributions WITHIN this dish.
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from . import config as C

warnings.filterwarnings("ignore")
ID_COLS = ["condition", "group", "field", "cell_id"]
OUT = C.OUTPUT / "explain"

# nicer display names for the headline biology
NICE = {
    "mito_count": "Mito count (fragmentation)",
    "mito_density": "Mito density (mass/cell)",
    "mito_mean_form_factor": "Mito form factor",
    "mito_branching_index": "Mito branching index",
    "mito_intensity_proxy": "Mito intensity (proxy)",
    "mito_mean_object_area": "Mito object area",
    "nuc_area": "Nuclear area",
    "nuc_mean_intensity": "Nuclear Hoechst intensity",
    "cell_area": "Cell area (2D)",
    "cell_elongation": "Cell elongation",
}


def load():
    df = pd.read_csv(C.resolve_data(C.FEATURE_DIR / "single_cell_features.csv", "single_cell_features.csv"))
    feats = [c for c in df.columns if c not in ID_COLS + C.META_COLS]
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce")
    feats = [c for c in feats if df[c].notna().sum() > 0 and df[c].nunique() > 1]
    return df, feats


# ----------------------------------------------------------------------
def kruskal_dunn(df, feats):
    """Kruskal-Wallis across conditions + Mann-Whitney vs DMSO (Bonferroni)."""
    rows = []
    groups = {c: df[df.condition == c] for c in C.CONDITIONS}
    others = [c for c in C.CONDITIONS if c != "DMSO"]
    for f in feats:
        samples = [groups[c][f].dropna() for c in C.CONDITIONS]
        if min(len(s) for s in samples) < 3:
            continue
        H, p = stats.kruskal(*samples)
        rec = {"feature": f, "kruskal_H": H, "kruskal_p": p}
        for c in others:
            a, b = groups[c][f].dropna(), groups["DMSO"][f].dropna()
            try:
                _, pw = stats.mannwhitneyu(a, b, alternative="two-sided")
            except ValueError:
                pw = np.nan
            rec[f"p_{c}_vs_DMSO"] = pw * len(others)   # Bonferroni
        rows.append(rec)
    res = pd.DataFrame(rows).sort_values("kruskal_p")
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "stats_kruskal_dunn.csv", index=False)
    return res


def _stars(p):
    if p is None or np.isnan(p):
        return "ns"
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "ns"


def violin(df, feat, stats_row=None):
    data = [df[df.condition == c][feat].dropna().values for c in C.CONDITIONS]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    parts = ax.violinplot(data, showmeans=True, showextrema=False)
    for pc in parts["bodies"]:
        pc.set_alpha(0.6)
    ax.set_xticks(range(1, 6))
    ax.set_xticklabels(C.CONDITIONS)
    ax.set_ylabel(NICE.get(feat, feat))
    title = NICE.get(feat, feat)
    if stats_row is not None:
        title += f"   (Kruskal p={stats_row['kruskal_p']:.1e})"
        ymax = max((np.nanmax(d) if len(d) else 0) for d in data)
        for i, c in enumerate([x for x in C.CONDITIONS if x != "DMSO"]):
            p = stats_row.get(f"p_{c}_vs_DMSO", np.nan)
            xi = C.CONDITIONS.index(c) + 1
            ax.text(xi, ymax * 1.02, _stars(p), ha="center", fontsize=11)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / f"violin_{feat}.png", dpi=150)
    plt.close(fig)


def violin_panel(df, feat_list, stats_df):
    n = len(feat_list)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.2 * rows))
    axes = np.array(axes).reshape(-1)
    srow = {r["feature"]: r for _, r in stats_df.iterrows()}
    for ax, feat in zip(axes, feat_list):
        data = [df[df.condition == c][feat].dropna().values for c in C.CONDITIONS]
        parts = ax.violinplot(data, showmeans=True, showextrema=False)
        for pc in parts["bodies"]:
            pc.set_alpha(0.6)
        ax.set_xticks(range(1, 6)); ax.set_xticklabels(C.CONDITIONS, fontsize=7)
        ax.set_title(NICE.get(feat, feat), fontsize=9)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Top discriminating single-cell features", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "violin_panel_top.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------
def shap_explain(df, feats):
    import shap
    X = df[feats].fillna(df[feats].median())
    Xs = pd.DataFrame(StandardScaler().fit_transform(X), columns=feats)
    y = df["condition"].values
    clf = RandomForestClassifier(n_estimators=400, random_state=0,
                                 class_weight="balanced", n_jobs=-1).fit(Xs, y)
    expl = shap.TreeExplainer(clf)
    sv = expl.shap_values(Xs)               # list per class OR 3D array

    # normalise to list-per-class
    classes = list(clf.classes_)
    if isinstance(sv, list):
        sv_list = sv
    else:  # (n, features, classes)
        sv_list = [sv[:, :, k] for k in range(sv.shape[2])]

    # global beeswarm (mean across classes)
    mean_abs = np.mean([np.abs(s) for s in sv_list], axis=0)
    plt.figure()
    shap.summary_plot(mean_abs, Xs, plot_type="bar", show=False, max_display=20)
    plt.tight_layout(); plt.savefig(OUT / "shap_bar.png", dpi=150); plt.close()

    plt.figure()
    shap.summary_plot(sv_list[classes.index("bgal")], Xs, show=False, max_display=20)
    plt.title("SHAP beeswarm — senescence (bgal) class")
    plt.tight_layout(); plt.savefig(OUT / "shap_summary.png", dpi=150); plt.close()

    # per-class bar
    for k, cls in enumerate(classes):
        order = np.argsort(np.abs(sv_list[k]).mean(0))[::-1][:15]
        plt.figure(figsize=(6, 5))
        plt.barh([feats[i] for i in order][::-1],
                 np.abs(sv_list[k]).mean(0)[order][::-1])
        plt.title(f"SHAP importance — {cls}")
        plt.tight_layout(); plt.savefig(OUT / f"shap_{cls}_bar.png", dpi=150); plt.close()
    print(f"[shap] saved beeswarm + per-class bars to {OUT}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, feats = load()
    print(f"{len(df)} cells, {len(feats)} features")
    sdf = kruskal_dunn(df, feats)
    top = sdf.head(9)["feature"].tolist()
    print("Top features by Kruskal-Wallis:", top)
    for _, r in sdf.head(15).iterrows():
        violin(df, r["feature"], r)
    violin_panel(df, top, sdf)
    shap_explain(df, feats)
    print(f"All explainability outputs in {OUT}")


if __name__ == "__main__":
    main()
