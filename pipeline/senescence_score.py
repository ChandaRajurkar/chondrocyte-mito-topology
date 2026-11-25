"""
(b) Inflammation-vs-senescence binary model + continuous senescence score.

Run after run_pipeline:
    python -m pipeline.senescence_score

Idea:
  * Train a binary classifier on the four perturbed conditions:
        inflammation = {IL13, TNFa}   vs   senescence = {H2o2, bgal}
  * The model's P(senescence) becomes a CONTINUOUS senescence score in
    [0,1] for every single cell.
  * Scores for the inflammation/senescence cells are out-of-fold
    (cross_val_predict) so they are not over-fit. DMSO control cells are
    scored by a model fit on all four perturbed conditions, giving an
    independent baseline.
  * This exposes single-cell HETEROGENEITY: what fraction of H2O2 cells
    are already 'senescent-like', and whether some inflammation cells
    drift toward the senescent phenotype.

Outputs (output/senescence/):
    senescence_scores.csv        per-cell score + condition + group
    score_distributions.png      score density per condition
    score_fraction_bar.png       % cells above threshold per condition
    roc_inflammation_vs_sen.png  ROC of the binary separation
    binary_report.txt            metrics + n=1 caveat
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve, classification_report

from . import config as C

warnings.filterwarnings("ignore")
ID_COLS = ["condition", "group", "field", "cell_id"]
OUT = C.OUTPUT / "senescence"

INFLAMMATION = ["IL13", "TNFa"]
SENESCENCE = ["H2o2", "bgal"]
THRESHOLD = 0.5


def load():
    df = pd.read_csv(C.resolve_data(C.FEATURE_DIR / "single_cell_features.csv", "single_cell_features.csv"))
    feats = [c for c in df.columns if c not in ID_COLS + C.META_COLS]
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce")
    feats = [c for c in feats if df[c].notna().sum() > 0 and df[c].nunique() > 1]
    df[feats] = df[feats].fillna(df[feats].median())
    return df, feats


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, feats = load()
    scaler = StandardScaler().fit(df[feats])
    Xall = scaler.transform(df[feats])

    perturbed = df[df.condition.isin(INFLAMMATION + SENESCENCE)].copy()
    Xp = scaler.transform(perturbed[feats])
    yp = perturbed.condition.isin(SENESCENCE).astype(int).values   # 1 = senescence

    clf = RandomForestClassifier(n_estimators=500, random_state=0,
                                 class_weight="balanced", n_jobs=-1)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    oof = cross_val_predict(clf, Xp, yp, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    auc = roc_auc_score(yp, oof)

    # fit on all perturbed -> score DMSO baseline
    clf.fit(Xp, yp)
    score = clf.predict_proba(Xall)[:, 1]

    df["senescence_score"] = score
    # overwrite perturbed cells with their out-of-fold scores (honest)
    df.loc[perturbed.index, "senescence_score"] = oof

    cols = ID_COLS + ["senescence_score"]
    df[cols].to_csv(OUT / "senescence_scores.csv", index=False)

    # ---- report
    rep = classification_report(yp, (oof > THRESHOLD).astype(int),
                                target_names=["inflammation", "senescence"],
                                zero_division=0)
    caveat = (f"\nROC-AUC (inflammation vs senescence, 5-fold cell-level CV): {auc:.3f}\n"
              "\n*** n = 1 BIOLOGICAL REPLICATE -- CV is across cells from one\n"
              "dish, measuring cell separability, not biological generalisation. ***\n")
    (OUT / "binary_report.txt").write_text(rep + caveat, encoding="utf-8")
    print(rep); print(caveat)

    # ---- score distributions
    plt.figure(figsize=(7, 4.5))
    for c in C.CONDITIONS:
        s = df[df.condition == c]["senescence_score"]
        plt.hist(s, bins=25, histtype="step", lw=2, density=True, label=c)
    plt.axvline(THRESHOLD, ls="--", c="k", lw=1)
    plt.xlabel("Senescence score  P(senescence)"); plt.ylabel("density")
    plt.title("Per-cell senescence score by condition")
    plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(OUT / "score_distributions.png", dpi=600); plt.close()

    # ---- fraction above threshold (heterogeneity)
    frac = (df.assign(hi=df.senescence_score > THRESHOLD)
              .groupby("condition")["hi"].mean().reindex(C.CONDITIONS))
    plt.figure(figsize=(6, 4), dpi=600)
    plt.bar(frac.index, frac.values * 100,
            color=["#888", "#f5a", "#f5a", "#5af", "#5af"])
    plt.ylabel(f"% cells senescent-like (score>{THRESHOLD})", fontsize=10, fontweight='bold')
    plt.title("Single-cell senescence burden per condition", fontsize=11, fontweight='bold')
    for i, v in enumerate(frac.values):
        plt.text(i, v * 100 + 1, f"{v*100:.0f}%", ha="center", fontsize=9, fontweight='bold')
    plt.tight_layout(); plt.savefig(OUT / "score_fraction_bar.png", dpi=600); plt.close()

    # ---- ROC
    fpr, tpr, _ = roc_curve(yp, oof)
    plt.figure(figsize=(5, 5), dpi=600)
    plt.plot(fpr, tpr, lw=2.5, color="#BE123C", label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.7)
    plt.xlabel("False Positive Rate (FPR)", fontsize=10, fontweight='bold')
    plt.ylabel("True Positive Rate (TPR)", fontsize=10, fontweight='bold')
    plt.title("Inflammation vs Senescence (Hold-out CV)", fontsize=11, fontweight='bold')
    plt.legend(fontsize=10, loc="lower right"); plt.tight_layout()
    plt.savefig(OUT / "roc_inflammation_vs_sen.png", dpi=600); plt.close()

    print("Senescent-like fraction per condition:")
    print((frac * 100).round(1).to_string())
    print(f"\nAll outputs in {OUT}")


if __name__ == "__main__":
    main()
