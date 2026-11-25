"""
Stage 7c — Consolidated, results-agnostic report (review B1/B2).

Collects every stage's outputs into report/REPORT.md and a single
like-for-like leaderboard (all rows evaluated on the SAME field-grouped
hold-out fold). The report leads with the design limitations so numbers
cannot be read as biological generalisation.
"""
import pandas as pd

from . import config as C


def _read(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _to_md(df):
    try:
        return df.to_markdown(index=False)
    except ImportError:
        cols = [str(c) for c in df.columns]
        lines = [
            "| " + " | ".join(cols) + " |",
            "|" + "|".join("---" for _ in cols) + "|",
        ]
        for row in df.itertuples(index=False):
            vals = []
            for v in row:
                if pd.isna(v):
                    vals.append("")
                elif isinstance(v, float):
                    vals.append(f"{v:.4g}")
                else:
                    vals.append(str(v))
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines)


def run_report():
    C.ensure_dirs()
    parts = ["# Revised-Architecture Run Report\n"]
    parts.append(
        "> **Design limitations (read first):** n = 1 biological replicate; "
        "one well per condition (condition is confounded with well/session — "
        "probed by the `rf_intensity_free_control` model, not eliminated); "
        "2D single-plane imaging (graph topology may contain projection-induced "
        "junctions). All numbers below are **within-experiment separability**, "
        "not biological generalisation.\n")
    parts.append(
        "> **Segmentation note:** features and crops are extracted from RAW "
        "channels. Per-field normalization was tested and rejected — against "
        "the 10 manual masks it lowered detection F1@IoU0.5 from 0.542 to "
        "0.423 by over-splitting nuclei (see `config.NORMALIZE_FOR_SEGMENTATION`).\n")

    att = _read(C.FEAT_DIR / "consort_attrition.csv")
    if att is None:
        att = _read(C.DATA_DIR / "consort_attrition.csv")
    if att is not None:
        parts.append("## Sample attrition (CONSORT)\n")
        parts.append(_to_md(att) + "\n")

    lb_rows = []
    fm = _read(C.MODEL_DIR / "feature_models_leaderboard.csv")
    if fm is not None:
        lb_rows.append(fm)
    # every crop-based model writes <tag>_report.csv into DEEP_DIR
    dp = _read(C.DEEP_DIR / "cnn_holdout_report.csv")
    if dp is not None:
        lb_rows.append(dp)
    for p in sorted(C.DEEP_DIR.glob("*_report.csv")):
        if p.name.endswith("_classreport.csv"):
            continue
        r = _read(p)
        if r is not None and "model" in r.columns:
            lb_rows.append(r)
    if lb_rows:
        lb = pd.concat(lb_rows, ignore_index=True)
        lb = lb.drop_duplicates(subset="model", keep="last")
        cols = [c for c in ["model", "n", "n_features", "oof_accuracy",
                            "oof_macro_f1", "holdout_accuracy",
                            "holdout_macro_f1", "holdout_bgal_f1"]
                if c in lb.columns]
        lb = lb[cols].sort_values("holdout_accuracy", ascending=False)
        lb.to_csv(C.REPORT_DIR / "leaderboard_like_for_like.csv", index=False)
        parts.append("## Model leaderboard (like-for-like: same field-grouped "
                     f"hold-out fold {C.HOLDOUT_FOLD})\n")
        parts.append(_to_md(lb) + "\n")
        parts.append(
            "_Crop-based models (`*_crops`, `vit_*`, `resnet18_*`, "
            "`vision_mamba_*`) use 64x64 cell-centroid [mito, nucleus, DIC] "
            "crops. The GPU ViT/Mamba runs in `../output/deep_image_models/` "
            "used 112x112 nucleus-anchored [mito, nucleus, overlay] crops on a "
            "different split and are NOT directly comparable to these rows. "
            "`vit_b16_linear_probe` is a frozen-feature probe and "
            "`vit_b16_partial_finetune` unfreezes only the last 2 encoder "
            "blocks — neither reproduces the fully fine-tuned GPU ViT._\n")

    ab = _read(C.MODEL_DIR / "ablation_common_subset.csv")
    if ab is not None:
        parts.append("## Modality ablation (graph-eligible common subset)\n")
        parts.append(_to_md(ab) + "\n")

    st = _read(C.STATS_DIR / "field_level_kw_fdr.csv")
    if st is not None:
        parts.append("## Top features — field-level Kruskal-Wallis + BH-FDR\n")
        parts.append(_to_md(st.head(15)) + "\n")

    sn = _read(C.SENES_DIR / "senescence_summary.csv")
    if sn is not None:
        parts.append("## Calibrated senescence score\n")
        parts.append(_to_md(sn) + "\n")

    bt = _read(C.STATS_DIR / "headline_bootstrap_cis.csv")
    if bt is not None:
        parts.append("## Headline features — field-bootstrap 95% CIs\n")
        parts.append(_to_md(bt) + "\n")

    out = C.REPORT_DIR / "REPORT.md"
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"[report] {out}")
    return out


if __name__ == "__main__":
    run_report()
