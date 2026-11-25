"""
(c) Grouped (replicate-aware) cross-validation scaffolding.

Run after run_pipeline:
    python -m pipeline.grouped_cv                 # field-grouped (current data)
    python -m pipeline.grouped_cv --make-template # write replicate_map_template.csv

WHY THIS EXISTS
---------------
Naive cross-validation that splits across single CELLS leaks information:
cells from the same image are correlated, so the model can 'recognise the
image' instead of the biology, inflating accuracy. The publishable
standard is GROUPED CV, where every fold keeps all cells of a given
biological replicate together (train and test never share a replicate).

CURRENT DATA = n=1 biological replicate, so true replicate-grouped CV is
impossible. This module does two useful things now:
  1. Quantifies the leakage: naive cell-level CV vs FIELD-grouped CV.
     Fields are NOT independent biological replicates, but grouping by
     field is a strict lower bound and exposes how optimistic the naive
     number is.
  2. Provides the EXACT pipeline you will run once you have >=3 replicates:
     fill in replicate_map.csv (condition, field, replicate) and this
     script switches to true replicate-grouped CV automatically.

Outputs (output/grouped_cv/):
    grouped_cv_report.txt     naive vs grouped accuracy/F1 side by side
    cv_comparison.png         bar chart of the two estimates
"""
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report

from . import config as C

warnings.filterwarnings("ignore")
ID_COLS = ["condition", "group", "field", "cell_id"]
OUT = C.OUTPUT / "grouped_cv"
REPLICATE_MAP = C.FEATURE_DIR / "replicate_map.csv"


def load():
    df = pd.read_csv(C.resolve_data(C.FEATURE_DIR / "single_cell_features.csv", "single_cell_features.csv"))
    feats = [c for c in df.columns if c not in ID_COLS + C.META_COLS]
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce")
    feats = [c for c in feats if df[c].notna().sum() > 0 and df[c].nunique() > 1]
    df[feats] = df[feats].fillna(df[feats].median())
    return df, feats


def make_template():
    """Write a replicate-map template the user fills in with real replicate ids."""
    df = pd.read_csv(C.resolve_data(C.FEATURE_DIR / "single_cell_features.csv", "single_cell_features.csv"))
    fields = df[["condition", "field"]].drop_duplicates().sort_values(["condition", "field"])
    fields["replicate"] = ""        # <-- user fills: e.g. rep1 / rep2 / rep3
    path = C.FEATURE_DIR / "replicate_map_template.csv"
    fields.to_csv(path, index=False)
    print(f"[template] {path}\n"
          f"  Fill the 'replicate' column with the biological replicate of each\n"
          f"  field (e.g. rep1/rep2/rep3), save as replicate_map.csv, then rerun.")


def _grouping(df):
    """Return (group_array, group_kind). Prefer real replicate map if present."""
    if REPLICATE_MAP.exists():
        m = pd.read_csv(REPLICATE_MAP)
        key = df["condition"] + "||" + df["field"]
        lut = {f"{r.condition}||{r.field}": r.replicate for r in m.itertuples()}
        groups = key.map(lut)
        if groups.isna().any():
            raise ValueError("replicate_map.csv does not cover all fields")
        # group must be unique per (condition) for stratification to make sense
        return (df["condition"] + "::" + groups.astype(str)).values, "replicate"
    # fallback: group by field (pseudo-replicate, lower bound)
    return (df["condition"] + "::" + df["field"]).values, "field"


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    df, feats = load()
    X = StandardScaler().fit_transform(df[feats])
    y = df["condition"].values
    groups, kind = _grouping(df)
    n_groups_per_class = pd.Series(groups).groupby(y).nunique()
    n_splits = int(max(2, min(5, n_groups_per_class.min())))

    clf = RandomForestClassifier(n_estimators=400, random_state=0,
                                 class_weight="balanced", n_jobs=-1)

    # naive cell-level CV
    naive_cv = StratifiedKFold(5, shuffle=True, random_state=0)
    yp_naive = cross_val_predict(clf, X, y, cv=naive_cv, n_jobs=-1)
    acc_n, f1_n = accuracy_score(y, yp_naive), f1_score(y, yp_naive, average="macro")

    # grouped CV (no group shared between train/test)
    gcv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
    yp_grp = cross_val_predict(clf, X, y, cv=gcv, groups=groups, n_jobs=-1)
    acc_g, f1_g = accuracy_score(y, yp_grp), f1_score(y, yp_grp, average="macro")

    lines = [
        f"Grouping unit : {kind}  ({pd.Series(groups).nunique()} groups, "
        f"{n_splits}-fold)",
        "",
        f"{'Scheme':28s}{'accuracy':>10s}{'macro-F1':>10s}",
        f"{'naive cell-level CV':28s}{acc_n:>10.3f}{f1_n:>10.3f}",
        f"{'GROUPED CV ('+kind+')':28s}{acc_g:>10.3f}{f1_g:>10.3f}",
        "",
        f"Leakage inflation (accuracy): {acc_n-acc_g:+.3f}",
        "",
        "Per-class report under GROUPED CV:",
        classification_report(y, yp_grp, labels=C.CONDITIONS, zero_division=0),
    ]
    if kind == "field":
        lines += [
            "*** NOTE: grouped by FIELD, not biological replicate (n=1). ***",
            "Fields are not independent; this is a LOWER-BOUND honesty check,",
            "not a publishable generalisation estimate. Provide replicate_map.csv",
            "with >=3 real biological replicates per condition for a valid claim.",
        ]
    report = "\n".join(lines)
    (OUT / "grouped_cv_report.txt").write_text(report, encoding="utf-8")
    print(report)

    plt.figure(figsize=(5.5, 4))
    plt.bar(["naive\ncell-level", f"grouped\n({kind})"], [acc_n, acc_g],
            color=["#d66", "#4a8"])
    plt.axhline(1 / len(C.CONDITIONS), ls="--", c="k", lw=1, label="chance")
    plt.ylabel("accuracy"); plt.ylim(0, 1)
    plt.title("Naive vs grouped cross-validation")
    for i, v in enumerate([acc_n, acc_g]):
        plt.text(i, v + 0.02, f"{v:.2f}", ha="center")
    plt.legend(); plt.tight_layout()
    plt.savefig(OUT / "cv_comparison.png", dpi=150); plt.close()
    print(f"\nAll outputs in {OUT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-template", action="store_true",
                    help="write replicate_map_template.csv and exit")
    args = ap.parse_args()
    if args.make_template:
        make_template()
    else:
        run()


if __name__ == "__main__":
    main()
