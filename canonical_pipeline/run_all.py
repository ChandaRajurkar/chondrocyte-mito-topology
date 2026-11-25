"""
Orchestrator for the canonical field-grouped pipeline.

    python -m canonical_pipeline.run_all              # full run
    python -m canonical_pipeline.run_all --limit 2    # smoke test
    python -m canonical_pipeline.run_all --skip-deep  # no CNN stage

Stage order (see canonical_pipeline/README.md for the schematic):
    1-3  extraction   segmentation + QC/attrition + features + crops
    4    governance   canonical field-grouped folds (all models share them)
    5a   models       RF / selected-RF / MLP-graph / SHAP / ablation
    5b   deep         small CNN on crops (same hold-out fold)
    6    stats        field-level KW + FDR, effect sizes, field bootstraps
    7    senescence, embedding, report
"""
import argparse
import time
import traceback

from . import config as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="fields per condition (smoke test)")
    ap.add_argument("--skip-deep", action="store_true")
    ap.add_argument("--skip-extraction", action="store_true",
                    help="reuse existing features/crops")
    args = ap.parse_args()
    C.ensure_dirs()
    log = open(C.OUT / "run_log.txt", "a", encoding="utf-8")

    def stage(name, fn, critical=False):
        t0 = time.time()
        print(f"\n{'=' * 60}\nSTAGE: {name}\n{'=' * 60}")
        try:
            fn()
            msg = f"[ok] {name} ({time.time() - t0:.0f}s)"
        except Exception:
            msg = f"[FAILED] {name}\n{traceback.format_exc()}"
            if critical:
                print(msg)
                log.write(msg + "\n")
                log.close()
                raise SystemExit(1)
        print(msg)
        log.write(msg + "\n")
        log.flush()

    if not args.skip_extraction:
        from .extraction import run_extraction
        stage("1-3 extraction (segment+QC+features+crops)",
              lambda: run_extraction(limit=args.limit), critical=True)

    from .governance import build_splits
    stage("4 governance (canonical grouped folds)", build_splits, critical=True)

    from .models_features import run_models
    stage("5a feature models (RF/SHAP/MLP-graph/ablation)", run_models)

    if not args.skip_deep:
        from .models_deep import run_deep
        stage("5b deep model (CNN on crops, same hold-out)", run_deep)

    from .stats_inference import run_stats
    stage("6 statistical inference (field-level, FDR, bootstrap)", run_stats)

    from .senescence import run_senescence
    stage("7a calibrated senescence score", run_senescence)

    from .embedding import run_embedding
    stage("7b unsupervised landscape", run_embedding)

    from .report import run_report
    stage("7c consolidated report", run_report)

    log.close()
    print("\nAll stages finished. See canonical_pipeline/output/report/REPORT.md")


if __name__ == "__main__":
    main()
