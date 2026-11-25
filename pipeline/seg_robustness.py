"""
Segmentation-robustness check: do the biological conclusions hold whether
cells are segmented by our tuned WATERSHED or by CELLPOSE?

Run after both full runs:
    python -m pipeline.run_pipeline --method watershed
    python -m pipeline.run_pipeline --method cellpose
    python -m pipeline.seg_robustness

Compares the two single-cell feature tables on:
  * per-condition means of the key discriminating features (trend agreement)
  * the inflammation-vs-senescence direction (mito fragmentation in bgal etc.)
  * 5-class RandomForest accuracy + senescence-burden fraction
  * correlation of per-condition feature means between the two methods

Outputs (output/seg_robustness/):
    robustness_condition_means.csv
    robustness_report.txt
    robustness_scatter.png      method-vs-method per-condition means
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
from sklearn.metrics import accuracy_score

from . import config as C

warnings.filterwarnings("ignore")
ID = ["condition", "group", "field", "cell_id"]
OUT = C.OUTPUT / "seg_robustness"
KEY = ["nuc_area", "nuc_mean_intensity", "cell_area", "cell_elongation",
       "mito_count", "mito_density", "mito_mean_object_area",
       "mito_mean_form_factor", "mito_branching_index", "mito_intensity_proxy"]


def _load(suffix):
    p = C.resolve_data(C.FEATURE_DIR / f"single_cell_features{suffix}.csv", f"single_cell_features{suffix}.csv")
    if not p.exists():
        return None
    df = pd.read_csv(p)
    feats = [c for c in df.columns if c not in ID + C.META_COLS]
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce")
    return df


def _acc(df):
    feats = [c for c in df.columns if c not in ID + C.META_COLS
             and df[c].notna().sum() > 0 and df[c].nunique() > 1]
    X = StandardScaler().fit_transform(df[feats].fillna(df[feats].median()))
    y = df["condition"].values
    clf = RandomForestClassifier(300, random_state=0, class_weight="balanced", n_jobs=-1)
    yp = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    return accuracy_score(y, yp)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    w = _load("")
    c = _load("_cellpose")
    if w is None or c is None:
        print("Need both single_cell_features.csv and "
              "single_cell_features_cellpose.csv (run both methods first).")
        return

    order = C.CONDITIONS
    wm = w.groupby("condition")[KEY].mean().reindex(order)
    cm = c.groupby("condition")[KEY].mean().reindex(order)
    comp = pd.concat({"watershed": wm, "cellpose": cm}, axis=1)
    comp.to_csv(OUT / "robustness_condition_means.csv")

    # per-feature correlation of the 5 condition means between methods
    corrs = {f: np.corrcoef(wm[f], cm[f])[0, 1] for f in KEY}
    # direction agreement: sign of (bgal - DMSO) for each feature
    agree = {f: np.sign(wm.loc["bgal", f] - wm.loc["DMSO", f]) ==
                np.sign(cm.loc["bgal", f] - cm.loc["DMSO", f]) for f in KEY}

    acc_w, acc_c = _acc(w), _acc(c)
    # senescence-burden proxy: just report cell counts + bgal mito_count both
    lines = [
        "SEGMENTATION ROBUSTNESS  (watershed vs cellpose)",
        f"cells: watershed={len(w)}  cellpose={len(c)}",
        f"5-class RF accuracy: watershed={acc_w:.3f}  cellpose={acc_c:.3f}",
        "",
        "Per-feature correlation of the 5 condition-means between methods",
        "(near 1.0 => the two segmentations give the same biological trend):",
    ]
    for f in KEY:
        flag = "OK " if agree[f] else "!! "
        lines.append(f"  {flag}{f:24s} r={corrs[f]:+.2f}   "
                     f"bgal-vs-DMSO direction {'agrees' if agree[f] else 'DIFFERS'}")
    mean_r = np.nanmean(list(corrs.values()))
    n_agree = sum(agree.values())
    lines += ["",
              f"Mean correlation across features: {mean_r:.2f}",
              f"Direction agreement (bgal vs DMSO): {n_agree}/{len(KEY)} features",
              "",
              "Interpretation: high correlation + full direction agreement means",
              "the inflammation-vs-senescence conclusions are robust to the",
              "choice of segmenter (a strong point for the methods section)."]
    report = "\n".join(lines)
    (OUT / "robustness_report.txt").write_text(report, encoding="utf-8")
    print(report)

    # scatter: watershed vs cellpose condition means (z-scored per feature)
    plt.figure(figsize=(6, 6))
    for f in KEY:
        wz = (wm[f] - wm[f].mean()) / (wm[f].std() + 1e-9)
        cz = (cm[f] - cm[f].mean()) / (cm[f].std() + 1e-9)
        plt.scatter(wz, cz, s=18)
    lim = [-2.2, 2.2]
    plt.plot(lim, lim, "k--", lw=1)
    plt.xlabel("watershed (z)"); plt.ylabel("cellpose (z)")
    plt.title(f"Condition-mean agreement (mean r={mean_r:.2f})")
    plt.tight_layout(); plt.savefig(OUT / "robustness_scatter.png", dpi=150)
    plt.close()
    print(f"\nOutputs in {OUT}")


if __name__ == "__main__":
    main()
