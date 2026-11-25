"""
Stage 5a — Feature-based models under the canonical grouped split.

Implements review items:
  A8 : redundancy screen (greedy |Spearman| filter) before RF, and the
       ablation is run on the graph-eligible COMMON subset so modality
       comparisons are apples-to-apples (A4).
  B4 : the graph-descriptor model is named what it is: an MLP on
       graph-level descriptors (not a "GNN").
  A2 : every evaluation uses the canonical folds; the leaderboard entry
       is the shared hold-out fold.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import spearmanr
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix)

from . import config as C
from . import governance as G


def _pipe_rf(n_estimators=400):
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler()),
                     ("rf", RandomForestClassifier(
                         n_estimators=n_estimators, class_weight="balanced",
                         random_state=C.SEED, n_jobs=-1))])


def _pipe_mlp():
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler()),
                     ("mlp", MLPClassifier(hidden_layer_sizes=(128, 64),
                                           max_iter=600, random_state=C.SEED))])


# ----------------------------------------------------------------------
def redundancy_screen(df, cols, rho_max=None):
    """Greedy |Spearman| redundancy filter (review A8): keep a feature only
    if its correlation with every already-kept feature is < rho_max.
    Features are visited in descending variance (after z-scaling)."""
    rho_max = rho_max or C.REDUNDANCY_RHO
    X = df[cols].copy()
    X = X.fillna(X.median(numeric_only=True))
    rho = np.abs(spearmanr(X.values, nan_policy="omit").statistic)
    rho = np.atleast_2d(rho)
    order = np.argsort(-X.var().values / (X.var().values + 1e-12) *
                       X.notna().mean().values)   # variance-, coverage-aware
    kept = []
    for i in order:
        if all(rho[i, j] < rho_max or np.isnan(rho[i, j]) for j in kept):
            kept.append(i)
    sel = [cols[i] for i in sorted(kept)]
    (C.MODEL_DIR / "selected_features.json").write_text(json.dumps(sel, indent=1))
    print(f"[screen] {len(cols)} -> {len(sel)} features (|rho| < {rho_max})")
    return sel


# ----------------------------------------------------------------------
def _oof_eval(df, cols, pipe_fn, subset=None, tag="model"):
    """Out-of-fold predictions over canonical folds + hold-out metrics.
    subset: optional boolean mask restricting rows (e.g. graph-eligible)."""
    data = df if subset is None else df[subset].reset_index(drop=True)
    y = data["condition"].values
    X = data[cols].values
    oof = np.empty(len(data), dtype=object)
    for k, tr, te in G.fold_iter(data):
        pipe = pipe_fn()
        pipe.fit(X[tr], y[tr])
        oof[te] = pipe.predict(X[te])
    acc = accuracy_score(y, oof)
    mf1 = f1_score(y, oof, average="macro")
    ho = data["fold"].values == C.HOLDOUT_FOLD
    res = dict(model=tag, n=len(data), n_features=len(cols),
               oof_accuracy=round(acc, 3), oof_macro_f1=round(mf1, 3),
               holdout_accuracy=round(accuracy_score(y[ho], oof[ho]), 3),
               holdout_macro_f1=round(f1_score(y[ho], oof[ho], average="macro"), 3),
               holdout_bgal_f1=round(f1_score(y[ho] == "bgal", oof[ho] == "bgal"), 3))
    rep = classification_report(y, oof, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(C.MODEL_DIR / f"{tag}_oof_report.csv")
    cm = confusion_matrix(y, oof, labels=C.CONDITIONS)
    fig, ax = plt.subplots(figsize=(5, 4.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(5), C.CONDITIONS, rotation=45)
    ax.set_yticks(range(5), C.CONDITIONS)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title(f"{tag} (OOF, field-grouped)")
    fig.colorbar(im, shrink=0.8)
    fig.tight_layout()
    fig.savefig(C.MODEL_DIR / f"{tag}_confusion.png", dpi=150)
    plt.close(fig)
    return res


# ----------------------------------------------------------------------
def shap_attribution(df, cols, tag="rf_selected", max_cells=400):
    """TreeSHAP on the hold-out fold (model fit on training folds only)."""
    import shap
    tr_mask, te_mask = G.holdout_masks(df)
    imp = SimpleImputer(strategy="median").fit(df.loc[tr_mask, cols])
    sc = StandardScaler().fit(imp.transform(df.loc[tr_mask, cols]))
    Xtr = sc.transform(imp.transform(df.loc[tr_mask, cols]))
    Xte = sc.transform(imp.transform(df.loc[te_mask, cols]))[:max_cells]
    rf = RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                random_state=C.SEED, n_jobs=-1)
    rf.fit(Xtr, df.loc[tr_mask, "condition"])
    sv = shap.TreeExplainer(rf).shap_values(Xte)
    if isinstance(sv, list):                     # old API: list per class
        sv = np.stack(sv, axis=-1)
    mean_abs = np.abs(sv).mean(axis=(0, 2))      # over cells and classes
    imp_df = (pd.DataFrame({"feature": cols, "mean_abs_shap": mean_abs})
              .sort_values("mean_abs_shap", ascending=False))
    imp_df.to_csv(C.MODEL_DIR / f"{tag}_shap_importance.csv", index=False)
    top = imp_df.head(20)[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#4878a8")
    ax.set_xlabel("mean |SHAP| (holdout fold, all classes)")
    ax.set_title("Top-20 feature attributions")
    fig.tight_layout()
    fig.savefig(C.MODEL_DIR / f"{tag}_shap_top20.png", dpi=150)
    plt.close(fig)
    print(f"[shap] top-5: {', '.join(imp_df.head(5)['feature'])}")
    return imp_df


# ----------------------------------------------------------------------
def ablation(df, results):
    """Modality ablation on the graph-eligible COMMON subset (A4/A8)."""
    eligible = df["graph_n_nodes"].fillna(0) >= C.GRAPH_MIN_NODES
    all_cols = G.feature_cols(df)
    mods = {name: [c for c in all_cols if c.startswith(p)]
            for name, p in C.MODALITY_PREFIXES.items()}
    combos = {**{f"only_{k}": v for k, v in mods.items()},
              "classical_morph": mods["nuclear"] + mods["cell"] + mods["mito_morph"],
              "graph_plus_spatial": mods["graph"] + mods["spatial"],
              "all_fused": all_cols}
    rows = []
    for name, cols in combos.items():
        if not cols:
            continue
        r = _oof_eval(df, cols, _pipe_rf, subset=eligible, tag=f"abl_{name}")
        rows.append(dict(combo=name, **{k: r[k] for k in
                         ("n", "n_features", "oof_accuracy", "oof_macro_f1")}))
    ab = pd.DataFrame(rows).sort_values("oof_accuracy", ascending=False)
    ab.to_csv(C.MODEL_DIR / "ablation_common_subset.csv", index=False)
    print("[ablation]")
    print(ab.to_string(index=False))
    results["ablation"] = ab
    return ab


# ----------------------------------------------------------------------
def run_models():
    C.ensure_dirs()
    df = G.load_dataset()
    cols = G.feature_cols(df)
    results, leaderboard = {}, []

    r = _oof_eval(df, cols, _pipe_rf, tag="rf_all_features")
    leaderboard.append(r)

    sel = redundancy_screen(df, cols)
    r2 = _oof_eval(df, sel, _pipe_rf, tag="rf_selected_features")
    leaderboard.append(r2)

    # B4: honest name — MLP on graph-level descriptors, graph-eligible cells
    gcols = [c for c in cols if c.startswith("graph_")]
    eligible = df["graph_n_nodes"].fillna(0) >= C.GRAPH_MIN_NODES
    r3 = _oof_eval(df, gcols, _pipe_mlp, subset=eligible,
                   tag="mlp_graph_descriptors")
    leaderboard.append(r3)

    # A5 illumination-robustness control: refit using only SHAPE/TOPOLOGY
    # features, dropping everything intensity-derived. Per-well illumination
    # or staining gain cannot be exploited by this model, so accuracy close to
    # the full model means the separation is morphological, not photometric.
    shape_cols = [c for c in cols
                  if not any(m in c for m in C.INTENSITY_FEATURE_MARKERS)]
    r4 = _oof_eval(df, shape_cols, _pipe_rf, tag="rf_intensity_free_control")
    leaderboard.append(r4)
    print(f"[A5 control] intensity-free features: {len(shape_cols)}/{len(cols)}")

    shap_attribution(df, sel)
    ablation(df, results)

    lb = pd.DataFrame(leaderboard)
    lb.to_csv(C.MODEL_DIR / "feature_models_leaderboard.csv", index=False)
    print("[models]")
    print(lb.to_string(index=False))
    return lb


if __name__ == "__main__":
    run_models()
