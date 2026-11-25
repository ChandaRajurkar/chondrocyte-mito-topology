"""
Stage 4 — Data governance: ONE canonical field-grouped split (review A2).

Every model family (RF, feature-selection RF, MLP-on-graph-descriptors,
ablation, CNN on crops, embedding, senescence score) consumes the SAME
StratifiedGroupKFold assignment, grouped by imaging field, written once to
governance/canonical_splits.csv. Fold `HOLDOUT_FOLD` doubles as the
like-for-like hold-out for the model leaderboard.

Scalers/imputers are always fit on training folds only — enforced by
using sklearn Pipelines inside per-fold loops downstream.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C


def _resolve_input(primary, fallback_name):
    if primary.exists():
        return primary
    alt = C.DATA_DIR / fallback_name
    if alt.exists():
        return alt
    return primary


def build_splits():
    df = pd.read_csv(_resolve_input(C.FEAT_DIR / "single_cell_features.csv", "single_cell_features.csv"))
    sgkf = StratifiedGroupKFold(n_splits=C.N_FOLDS, shuffle=True,
                                random_state=C.SEED)
    fold = np.full(len(df), -1, dtype=int)
    for k, (_, te) in enumerate(sgkf.split(df, df["condition"], df["field"])):
        fold[te] = k
    df["fold"] = fold
    assert (df["fold"] >= 0).all()
    # leakage check: every field lives in exactly one fold
    per_field = df.groupby("field")["fold"].nunique()
    assert (per_field == 1).all(), "field appears in more than one fold!"

    df.to_csv(C.SPLIT_DIR / "features_with_folds.csv", index=False)
    df[["condition", "field", "cell_id", "fold"]].to_csv(
        C.SPLIT_DIR / "canonical_splits.csv", index=False)

    summary = df.pivot_table(index="fold", columns="condition",
                             values="cell_id", aggfunc="count", fill_value=0)
    summary.to_csv(C.SPLIT_DIR / "fold_condition_counts.csv")
    print("[governance] canonical field-grouped folds written")
    print(summary.to_string())
    return df


def load_dataset():
    """Feature table with canonical folds attached."""
    return pd.read_csv(_resolve_input(C.SPLIT_DIR / "features_with_folds.csv", "features_with_folds.csv"))


def feature_cols(df):
    """All numeric modelling features (metadata excluded)."""
    num = df.select_dtypes("number").columns
    return [c for c in num if c not in C.META_COLS]


def fold_iter(df):
    """Yield (k, train_idx, test_idx) positional indices for each fold."""
    for k in range(C.N_FOLDS):
        te = np.where(df["fold"].values == k)[0]
        tr = np.where(df["fold"].values != k)[0]
        yield k, tr, te


def holdout_masks(df):
    """Boolean train/test masks for the like-for-like hold-out fold."""
    test = df["fold"].values == C.HOLDOUT_FOLD
    return ~test, test


if __name__ == "__main__":
    C.ensure_dirs()
    build_splits()
