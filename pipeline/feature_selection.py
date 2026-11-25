"""
Priority-1 Model Improvement: Feature Selection.

Systematically identifies the optimal feature subset to improve RF (and all
tabular classifiers) by removing noisy, redundant, and low-information features.

Three complementary strategies (run sequentially):
  1. Mutual Information (MI) ranking — drop features with near-zero MI
  2. Correlation-based redundancy removal (mRMR-like) — remove highly
     correlated pairs, keeping the one with higher MI
  3. RFECV (Recursive Feature Elimination with CV) — find the smallest
     subset that maximises grouped-CV accuracy

Run:
    python -m pipeline.feature_selection

Outputs (output/feature_selection/):
    mi_ranking.csv                  MI scores for all features
    correlation_clusters.csv        Groups of correlated features
    rfecv_selected_features.csv     Final selected feature list
    feature_selection_report.txt    Full comparison report
    feature_selection_comparison.png  Visual comparison
    selected_feature_importances.png  SHAP-style importance of selected set
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.feature_selection import mutual_info_classif, RFECV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, classification_report

from . import config as C

warnings.filterwarnings("ignore")

ID_COLS = ["condition", "group", "field", "cell_id"]
OUT = C.OUTPUT / "feature_selection"


def load():
    """Load feature table, return (df, feature_names)."""
    df = pd.read_csv(C.resolve_data(C.FEATURE_DIR / "single_cell_features.csv", "single_cell_features.csv"))
    feats = [c for c in df.columns if c not in ID_COLS + C.META_COLS]
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce")
    feats = [c for c in feats if df[c].notna().sum() > 0 and df[c].nunique() > 1]
    df[feats] = df[feats].fillna(df[feats].median())
    return df, feats


def _grouped_eval(X, y, groups, n_splits=5, **rf_kw):
    """Field-grouped CV accuracy + macro-F1 for RF."""
    gcv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
    clf = RandomForestClassifier(n_estimators=400, random_state=0,
                                 class_weight="balanced", n_jobs=-1, **rf_kw)
    yp = cross_val_predict(clf, X, y, cv=gcv, groups=groups, n_jobs=-1)
    return accuracy_score(y, yp), f1_score(y, yp, average="macro"), yp


# ======================================================================
# STEP 1: Mutual Information Ranking
# ======================================================================
def mutual_information_ranking(df, feats):
    """Rank features by MI with the condition label."""
    print("\n" + "=" * 60)
    print("STEP 1: Mutual Information Ranking")
    print("=" * 60)

    X = df[feats].values
    Xs = StandardScaler().fit_transform(X)
    y = df["condition"].values

    mi = mutual_info_classif(Xs, y, random_state=0, n_neighbors=5)
    mi_df = pd.DataFrame({"feature": feats, "mi_score": mi})
    mi_df = mi_df.sort_values("mi_score", ascending=False).reset_index(drop=True)
    mi_df["rank"] = range(1, len(mi_df) + 1)

    # Categorise by MI thresholds
    mi_df["category"] = pd.cut(mi_df["mi_score"],
                                bins=[-1, 0.005, 0.02, 0.05, float("inf")],
                                labels=["noise", "low", "moderate", "informative"])

    OUT.mkdir(parents=True, exist_ok=True)
    mi_df.to_csv(OUT / "mi_ranking.csv", index=False)

    n_noise = (mi_df["category"] == "noise").sum()
    n_low = (mi_df["category"] == "low").sum()
    print(f"  Total features: {len(feats)}")
    print(f"  Noise (MI < 0.005): {n_noise}")
    print(f"  Low   (MI < 0.02):  {n_low}")
    print(f"  Top 10 by MI:")
    for _, row in mi_df.head(10).iterrows():
        print(f"    {row['rank']:2d}. {row['feature']:40s}  MI={row['mi_score']:.4f}")

    return mi_df


# ======================================================================
# STEP 2: Correlation-Based Redundancy Removal (mRMR-like)
# ======================================================================
def remove_redundant_correlated(df, feats, mi_df, corr_thresh=0.85):
    """Remove one of each pair of highly correlated features, keeping higher MI."""
    print(f"\n{'=' * 60}")
    print(f"STEP 2: Correlation Redundancy Removal (threshold={corr_thresh})")
    print("=" * 60)

    X = df[feats]
    corr = X.corr().abs()

    # Build MI lookup
    mi_lookup = dict(zip(mi_df["feature"], mi_df["mi_score"]))

    # Find highly correlated pairs
    drop_set = set()
    pairs = []
    for i in range(len(feats)):
        for j in range(i + 1, len(feats)):
            if corr.iloc[i, j] >= corr_thresh:
                fi, fj = feats[i], feats[j]
                mi_i = mi_lookup.get(fi, 0)
                mi_j = mi_lookup.get(fj, 0)
                # Drop the one with lower MI
                dropped = fi if mi_i < mi_j else fj
                kept = fj if mi_i < mi_j else fi
                drop_set.add(dropped)
                pairs.append({"kept": kept, "dropped": dropped,
                              "correlation": corr.iloc[i, j],
                              "mi_kept": max(mi_i, mi_j),
                              "mi_dropped": min(mi_i, mi_j)})

    pairs_df = pd.DataFrame(pairs)
    if not pairs_df.empty:
        pairs_df.to_csv(OUT / "correlation_clusters.csv", index=False)

    surviving = [f for f in feats if f not in drop_set]
    print(f"  Correlated pairs found: {len(pairs)}")
    print(f"  Features dropped: {len(drop_set)}")
    print(f"  Features surviving: {len(surviving)} / {len(feats)}")

    if pairs:
        print(f"  Example drops:")
        for p in pairs[:5]:
            print(f"    {p['dropped']:35s} ↔ {p['kept']:35s}  (r={p['correlation']:.2f})")

    return surviving, pairs_df


# ======================================================================
# STEP 3: RFECV — Recursive Feature Elimination with grouped CV
# ======================================================================
def rfecv_selection(df, candidate_feats, groups):
    """Run RFECV to find optimal feature count from candidate set."""
    print(f"\n{'=' * 60}")
    print("STEP 3: RFECV (Recursive Feature Elimination with CV)")
    print("=" * 60)

    X = StandardScaler().fit_transform(df[candidate_feats])
    y = df["condition"].values

    gcv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    estimator = RandomForestClassifier(n_estimators=400, random_state=0,
                                        class_weight="balanced", n_jobs=-1)

    print("  Running RFECV (this may take a few minutes)...")
    selector = RFECV(estimator, step=1, cv=gcv, scoring="accuracy",
                     min_features_to_select=5, n_jobs=-1)
    selector.fit(X, y, groups=groups)

    selected_mask = selector.support_
    selected_feats = [f for f, s in zip(candidate_feats, selected_mask) if s]
    rankings = selector.ranking_

    rfecv_df = pd.DataFrame({
        "feature": candidate_feats,
        "selected": selected_mask,
        "ranking": rankings
    }).sort_values("ranking")

    rfecv_df.to_csv(OUT / "rfecv_selected_features.csv", index=False)

    print(f"  Optimal feature count: {selector.n_features_}")
    print(f"  RFECV best accuracy: {selector.cv_results_['mean_test_score'].max():.3f}")
    print(f"  Selected features:")
    for f in selected_feats:
        print(f"    ✓ {f}")

    # Plot RFECV curve
    n_features_range = range(selector.min_features_to_select,
                              len(candidate_feats) + 1)
    scores = selector.cv_results_["mean_test_score"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(n_features_range, scores, "b-o", markersize=3, linewidth=1.5)
    ax.axvline(selector.n_features_, color="r", ls="--", lw=1.5,
               label=f"Optimal: {selector.n_features_} features")
    ax.set_xlabel("Number of Features", fontsize=12)
    ax.set_ylabel("Grouped CV Accuracy", fontsize=12)
    ax.set_title("RFECV: Accuracy vs Feature Count", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "rfecv_curve.png", dpi=600, bbox_inches="tight")
    plt.close()

    return selected_feats, rfecv_df


# ======================================================================
# COMPARISON: Baseline vs Selected Features
# ======================================================================
def compare_performance(df, all_feats, selected_feats, groups):
    """Compare RF with all features vs selected features."""
    print(f"\n{'=' * 60}")
    print("COMPARISON: Baseline vs Feature-Selected RF")
    print("=" * 60)

    y = df["condition"].values

    # Baseline (all features)
    X_all = StandardScaler().fit_transform(df[all_feats])
    acc_all, f1_all, yp_all = _grouped_eval(X_all, y, groups)

    # Selected features
    X_sel = StandardScaler().fit_transform(df[selected_feats])
    acc_sel, f1_sel, yp_sel = _grouped_eval(X_sel, y, groups)

    # Also try 3-class
    y3 = df["group"].values
    acc_all3, f1_all3, _ = _grouped_eval(X_all, y3, groups)
    acc_sel3, f1_sel3, _ = _grouped_eval(X_sel, y3, groups)

    report_all = classification_report(y, yp_all, labels=C.CONDITIONS, zero_division=0)
    report_sel = classification_report(y, yp_sel, labels=C.CONDITIONS, zero_division=0)

    print(f"\n  {'Task':<30s} {'Baseline':>10s} {'Selected':>10s} {'Change':>10s}")
    print(f"  {'-'*60}")
    print(f"  {'5-class Accuracy':<30s} {acc_all:>10.3f} {acc_sel:>10.3f} {acc_sel-acc_all:>+10.3f}")
    print(f"  {'5-class Macro-F1':<30s} {f1_all:>10.3f} {f1_sel:>10.3f} {f1_sel-f1_all:>+10.3f}")
    print(f"  {'3-class Accuracy':<30s} {acc_all3:>10.3f} {acc_sel3:>10.3f} {acc_sel3-acc_all3:>+10.3f}")
    print(f"  {'3-class Macro-F1':<30s} {f1_all3:>10.3f} {f1_sel3:>10.3f} {f1_sel3-f1_all3:>+10.3f}")
    print(f"  {'Features used':<30s} {len(all_feats):>10d} {len(selected_feats):>10d} {len(selected_feats)-len(all_feats):>+10d}")

    # Save report
    report_lines = [
        "Feature Selection Report",
        "=" * 60,
        "",
        f"Total features: {len(all_feats)} → Selected: {len(selected_feats)} "
        f"({len(all_feats) - len(selected_feats)} removed)",
        "",
        "Selected features:",
        *[f"  ✓ {f}" for f in selected_feats],
        "",
        f"{'Task':<30s} {'Baseline':>10s} {'Selected':>10s} {'Change':>10s}",
        "-" * 60,
        f"{'5-class Accuracy':<30s} {acc_all:>10.3f} {acc_sel:>10.3f} {acc_sel-acc_all:>+10.3f}",
        f"{'5-class Macro-F1':<30s} {f1_all:>10.3f} {f1_sel:>10.3f} {f1_sel-f1_all:>+10.3f}",
        f"{'3-class Accuracy':<30s} {acc_all3:>10.3f} {acc_sel3:>10.3f} {acc_sel3-acc_all3:>+10.3f}",
        f"{'3-class Macro-F1':<30s} {f1_all3:>10.3f} {f1_sel3:>10.3f} {f1_sel3-f1_all3:>+10.3f}",
        "",
        "Per-class report (5-class) — BASELINE (all features):",
        report_all,
        "Per-class report (5-class) — SELECTED features:",
        report_sel,
        "",
        "CAVEAT: n=1 biological replicate, field-grouped CV.",
    ]
    report_text = "\n".join(report_lines)
    (OUT / "feature_selection_report.txt").write_text(report_text, encoding="utf-8")

    # Comparison bar chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 5-class
    ax = axes[0]
    x = np.arange(2)
    bars_acc = ax.bar(x - 0.2, [acc_all, acc_sel], 0.35, label="Accuracy",
                       color=["#90CAF9", "#2196F3"])
    bars_f1 = ax.bar(x + 0.2, [f1_all, f1_sel], 0.35, label="Macro-F1",
                      color=["#A5D6A7", "#4CAF50"])
    ax.set_xticks(x)
    ax.set_xticklabels([f"Baseline\n({len(all_feats)} feats)",
                        f"Selected\n({len(selected_feats)} feats)"])
    ax.set_ylim(0, 1)
    ax.set_title("5-Class Classification", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for bar in list(bars_acc) + list(bars_f1):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                f"{h:.3f}", ha="center", fontsize=9)

    # 3-class
    ax = axes[1]
    bars_acc = ax.bar(x - 0.2, [acc_all3, acc_sel3], 0.35, label="Accuracy",
                       color=["#90CAF9", "#2196F3"])
    bars_f1 = ax.bar(x + 0.2, [f1_all3, f1_sel3], 0.35, label="Macro-F1",
                      color=["#A5D6A7", "#4CAF50"])
    ax.set_xticks(x)
    ax.set_xticklabels([f"Baseline\n({len(all_feats)} feats)",
                        f"Selected\n({len(selected_feats)} feats)"])
    ax.set_ylim(0, 1)
    ax.set_title("3-Class Classification", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for bar in list(bars_acc) + list(bars_f1):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                f"{h:.3f}", ha="center", fontsize=9)

    fig.suptitle("Feature Selection Impact on RF Performance (Field-Grouped CV)",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "feature_selection_comparison.png", dpi=600, bbox_inches="tight")
    plt.close()

    return {
        "baseline_5c_acc": acc_all, "selected_5c_acc": acc_sel,
        "baseline_5c_f1": f1_all, "selected_5c_f1": f1_sel,
        "baseline_3c_acc": acc_all3, "selected_3c_acc": acc_sel3,
    }


# ======================================================================
# Feature importance of the selected set
# ======================================================================
def plot_selected_importances(df, selected_feats, groups):
    """Train RF on selected features and plot importances."""
    X = StandardScaler().fit_transform(df[selected_feats])
    y = df["condition"].values
    clf = RandomForestClassifier(n_estimators=400, random_state=0,
                                 class_weight="balanced", n_jobs=-1)
    clf.fit(X, y)
    imp = clf.feature_importances_
    order = np.argsort(imp)[::-1]

    fig, ax = plt.subplots(figsize=(8, max(4, len(selected_feats) * 0.35)))
    y_pos = np.arange(len(selected_feats))
    ax.barh(y_pos, imp[order[::-1]], color="#42A5F5")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([selected_feats[i] for i in order[::-1]], fontsize=9)
    ax.set_xlabel("Feature Importance (Gini)", fontsize=11)
    ax.set_title("Selected Feature Importances (RF)", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "selected_feature_importances.png", dpi=600, bbox_inches="tight")
    plt.close()


# ======================================================================
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, feats = load()
    groups = (df["condition"] + "::" + df["field"]).values
    print(f"Loaded: {len(df)} cells, {len(feats)} features")

    # Step 1: MI ranking
    mi_df = mutual_information_ranking(df, feats)

    # Drop noise features (MI < 0.005)
    keep_mi = mi_df[mi_df["mi_score"] >= 0.005]["feature"].tolist()
    print(f"\n  After MI filter: {len(keep_mi)} features (dropped {len(feats) - len(keep_mi)} noise)")

    # Step 2: Remove correlated redundancy
    surviving, corr_df = remove_redundant_correlated(df, keep_mi, mi_df, corr_thresh=0.85)

    # Step 3: RFECV on surviving features
    selected, rfecv_df = rfecv_selection(df, surviving, groups)

    # Compare baseline vs selected
    results = compare_performance(df, feats, selected, groups)

    # Plot importances of selected set
    plot_selected_importances(df, selected, groups)

    # Save the final selected feature list (for use by other scripts)
    sel_df = pd.DataFrame({"feature": selected})
    sel_df.to_csv(OUT / "final_selected_features.csv", index=False)

    print(f"\n{'=' * 60}")
    print("DONE — All outputs in:", OUT)
    print(f"Selected {len(selected)} / {len(feats)} features")
    print(f"5-class: {results['baseline_5c_acc']:.3f} → {results['selected_5c_acc']:.3f}")
    print(f"3-class: {results['baseline_3c_acc']:.3f} → {results['selected_3c_acc']:.3f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
