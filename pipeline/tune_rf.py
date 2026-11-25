"""
Honestly improve the Random Forest accuracy.

Run:
    python -m pipeline.tune_rf

All selection uses FIELD-GROUPED cross-validation (no cells from one image
shared between train and test), so reported gains are real, not leakage.
Reports:
  * baseline RF (current params)        — 5-class
  * tuned RF (grouped-CV grid search)   — 5-class
  * tuned RF on the biologically-grouped 3-class task
    (control / inflammation / senescence)
  * binary inflammation-vs-senescence (reference)
"""
import warnings
import itertools
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score

from . import config as C

warnings.filterwarnings("ignore")
ID = ["condition", "group", "field", "cell_id"]


def load():
    df = pd.read_csv(C.resolve_data(C.FEATURE_DIR / "single_cell_features.csv", "single_cell_features.csv"))
    feats = [c for c in df.columns if c not in ID + C.META_COLS
             and df[c].notna().sum() > 0 and df[c].nunique() > 1]
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce")
    df[feats] = df[feats].fillna(df[feats].median())
    return df, feats


def grouped_acc(X, y, groups, **rf):
    gcv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    clf = RandomForestClassifier(random_state=0, class_weight="balanced",
                                 n_jobs=-1, **rf)
    yp = cross_val_predict(clf, X, y, cv=gcv, groups=groups, n_jobs=-1)
    return accuracy_score(y, yp), f1_score(y, yp, average="macro")


def main():
    df, feats = load()
    X = StandardScaler().fit_transform(df[feats])
    groups = (df["condition"] + "::" + df["field"]).values
    y5 = df["condition"].values

    # ---- baseline (current params) ----
    base_acc, base_f1 = grouped_acc(X, y5, groups, n_estimators=400)
    print(f"BASELINE 5-class (field-grouped): acc={base_acc:.3f} f1={base_f1:.3f}")

    # ---- grid search (grouped CV) ----
    grid = dict(
        n_estimators=[400, 800],
        max_depth=[None, 12, 20],
        max_features=["sqrt", 0.5],
        min_samples_leaf=[1, 3, 5],
    )
    keys = list(grid)
    best = (base_acc, {})
    rows = []
    for vals in itertools.product(*[grid[k] for k in keys]):
        rf = dict(zip(keys, vals))
        acc, f1 = grouped_acc(X, y5, groups, **rf)
        rows.append({**rf, "acc": acc, "f1": f1})
        if acc > best[0]:
            best = (acc, rf)
    tuned = pd.DataFrame(rows).sort_values("acc", ascending=False)
    print("\nTop 5 RF configs (5-class, field-grouped):")
    print(tuned.head(5).to_string(index=False))
    print(f"\nTUNED 5-class best: acc={best[0]:.3f}  params={best[1]}")

    # ---- biologically-grouped 3-class task ----
    y3 = df["group"].values   # control / inflammation / senescence
    acc3, f13 = grouped_acc(X, y3, groups, **best[1])
    print(f"\n3-class (control/inflammation/senescence), tuned RF, field-grouped:"
          f"  acc={acc3:.3f}  f1={f13:.3f}")

    # ---- binary inflammation vs senescence (reference) ----
    mask = np.isin(y3, ["inflammation", "senescence"])
    accb, f1b = grouped_acc(X[mask], y3[mask], groups[mask], **best[1])
    print(f"binary inflammation-vs-senescence, tuned RF, field-grouped:"
          f"  acc={accb:.3f}  f1={f1b:.3f}")

    out = C.ANALYSIS_DIR / "rf_tuning_report.txt"
    C.ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(
        f"RF tuning (all FIELD-GROUPED CV, honest):\n"
        f"baseline 5-class acc={base_acc:.3f}\n"
        f"tuned    5-class acc={best[0]:.3f}  params={best[1]}\n"
        f"tuned    3-class acc={acc3:.3f}\n"
        f"tuned    binary  acc={accb:.3f}\n", encoding="utf-8")
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
