"""
Stage 7a — Calibrated senescence score (review B6).

Explicit, fully specified scoring module:
  labels     : inflammation (IL13, TNFa) = 0  vs  senescence (H2o2, bgal) = 1
               DMSO is scored but NEVER used for fitting.
  evaluation : out-of-fold probabilities under the canonical field-grouped
               folds -> ROC-AUC.
  calibration: per-fold isotonic calibration (CalibratedClassifierCV) so the
               score is a usable probability, not a raw vote fraction.
  threshold  : Youden J on the out-of-fold ROC (rule stated, not implicit).
  uncertainty: per-condition "fraction senescent-like" with bootstrap CIs
               over FIELDS (review A6).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, roc_curve

from . import config as C
from . import governance as G


def _base_pipe():
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler()),
                     ("rf", RandomForestClassifier(
                         n_estimators=500, class_weight="balanced",
                         random_state=C.SEED, n_jobs=-1))])


def run_senescence():
    C.ensure_dirs()
    df = G.load_dataset()
    cols = G.feature_cols(df)

    fit_df = df[df["condition"].isin(C.BINARY_LABELS)].reset_index(drop=True)
    y = fit_df["condition"].map(C.BINARY_LABELS).values
    X = fit_df[cols].values

    # out-of-fold calibrated probabilities (canonical folds)
    oof = np.full(len(fit_df), np.nan)
    for k, tr, te in G.fold_iter(fit_df):
        model = CalibratedClassifierCV(_base_pipe(), method="isotonic", cv=3)
        model.fit(X[tr], y[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]
    auc = roc_auc_score(y, oof)
    fpr, tpr, thr = roc_curve(y, oof)
    youden = thr[np.argmax(tpr - fpr)]
    print(f"[senescence] OOF ROC-AUC = {auc:.3f}; Youden threshold = {youden:.3f}")

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(fpr, tpr, color="#a83232",
            label=f"OOF grouped CV (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title("Senescence score ROC (inflammation vs senescence)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(C.SENES_DIR / "roc_oof.png", dpi=150)
    plt.close(fig)

    # final model on ALL binary-labeled cells -> score every condition
    final = CalibratedClassifierCV(_base_pipe(), method="isotonic", cv=3)
    final.fit(X, y)
    df["senescence_score"] = final.predict_proba(df[cols].values)[:, 1]
    # for fitted cells report the honest out-of-fold score instead
    df.loc[df["condition"].isin(C.BINARY_LABELS), "oof_score"] = oof
    df["score_used"] = df["oof_score"].fillna(df["senescence_score"])
    df["senescent_like"] = df["score_used"] >= youden
    df[["condition", "field", "cell_id", "senescence_score", "oof_score",
        "score_used", "senescent_like"]].to_csv(
        C.SENES_DIR / "senescence_scores.csv", index=False)

    # per-condition fraction senescent-like + bootstrap CI over fields
    rng = np.random.RandomState(C.SEED)
    rows = []
    for cond in C.CONDITIONS:
        sub = df[df["condition"] == cond]
        frac_by_field = sub.groupby("field")["senescent_like"].mean().values
        bs = np.array([np.mean(rng.choice(frac_by_field, len(frac_by_field),
                                          replace=True))
                       for _ in range(C.N_BOOT)])
        rows.append(dict(condition=cond, n_cells=len(sub),
                         frac_senescent_like=sub["senescent_like"].mean(),
                         field_level_frac=np.mean(frac_by_field),
                         ci_lo=np.percentile(bs, 2.5),
                         ci_hi=np.percentile(bs, 97.5)))
    summ = pd.DataFrame(rows)
    summ.insert(1, "oof_auc", [round(auc, 3)] + [np.nan] * 4)
    summ.insert(2, "youden_threshold", [round(float(youden), 3)] + [np.nan] * 4)
    summ.to_csv(C.SENES_DIR / "senescence_summary.csv", index=False)
    print(summ.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    parts = [df.loc[df["condition"] == cond, "score_used"].values
             for cond in C.CONDITIONS]
    ax.violinplot(parts, showmedians=True)
    ax.axhline(youden, color="red", ls="--", lw=1,
               label=f"Youden threshold = {youden:.2f}")
    ax.set_xticks(range(1, 6), C.CONDITIONS)
    ax.set_ylabel("calibrated senescence score")
    ax.set_title("Per-condition senescence score (OOF for fitted classes)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(C.SENES_DIR / "score_distributions.png", dpi=150)
    plt.close(fig)
    return summ


if __name__ == "__main__":
    run_senescence()
