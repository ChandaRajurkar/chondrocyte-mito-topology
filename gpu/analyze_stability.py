"""
Stability analysis for a set of prediction files: OOF accuracy with
field-bootstrap 95% CIs, per-class F1, and pairwise McNemar tests.
Replaces the stale v1 STABILITY_ANALYSIS.md; the key new question is
whether ViT and ResNet18 are statistically distinguishable at all under
the masked protocol (they converged to 0.629 vs 0.623 OOF).

Reads every <OUT>/<model>_<tag>/<model>_predictions.npz it can find
(under ``results/gpu/`` by default, or ``CHONDRO_GPU_OUT``). Compare models within the SAME tag.

Run:  python analyze_stability.py                # tag v2 (default)
      python analyze_stability.py --tag unmasked
"""
import argparse
import os
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score

PKG = Path(__file__).resolve().parent
REPO_ROOT = PKG.parent
OUT = Path(os.environ.get("CHONDRO_GPU_OUT", REPO_ROOT / "results" / "gpu"))
SEED = 980


def field_bootstrap_ci(y, p, fields, n_boot=2000):
    rng = np.random.default_rng(SEED)
    uf = np.unique(fields)
    accs = []
    for _ in range(n_boot):
        pick = rng.choice(uf, size=len(uf), replace=True)
        idx = np.concatenate([np.flatnonzero(fields == f) for f in pick])
        accs.append(accuracy_score(y[idx], p[idx]))
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return lo, hi


def mcnemar(y, pa, pb):
    a_only = int(((pa == y) & (pb != y)).sum())
    b_only = int(((pb == y) & (pa != y)).sum())
    n = a_only + b_only
    if n == 0:
        return a_only, b_only, 0.0, 1.0
    chi2 = (abs(a_only - b_only) - 1) ** 2 / n
    p = 1 - stats.chi2.cdf(chi2, df=1)
    return a_only, b_only, chi2, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2")
    args = ap.parse_args()

    runs = {}
    for d in sorted(OUT.glob(f"*_{args.tag}")):
        for npz in d.glob("*_predictions.npz"):
            name = d.name.replace(f"_{args.tag}", "")
            z = np.load(npz, allow_pickle=True)
            scored = z["pred5"] >= 0
            runs[name] = {k: np.asarray(z[k])[scored]
                          for k in ("pred5", "true5", "field")}
    if not runs:
        raise SystemExit(f"no *_predictions.npz under outputs/*_{args.tag}/ — "
                         "run the training scripts first (--all-folds)")

    lines = [f"Stability analysis — tag '{args.tag}'", ""]
    for name, z in runs.items():
        y, p, f = z["true5"], z["pred5"], z["field"]
        acc = accuracy_score(y, p)
        lo, hi = field_bootstrap_ci(y, p, f)
        mf1 = f1_score(y, p, average="macro")
        bgal = f1_score(y == 4, p == 4)
        lines.append(f"{name:10s} OOF acc {acc:.3f} [95% CI {lo:.3f}, {hi:.3f}]"
                     f"  macro-F1 {mf1:.3f}  bgal F1 {bgal:.3f}  n={len(y)}")
    lines.append("")

    names = list(runs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            za, zb = runs[a], runs[b]
            if len(za["true5"]) != len(zb["true5"]):
                lines.append(f"{a} vs {b}: different cell counts, skipped")
                continue
            ao, bo, chi2, p = mcnemar(za["true5"], za["pred5"], zb["pred5"])
            verdict = "significant" if p < 0.05 else "NOT significant"
            lines.append(f"McNemar {a} vs {b}: {a}-only {ao}, {b}-only {bo}, "
                         f"chi2={chi2:.2f}, p={p:.4f} -> {verdict}")

    report = "\n".join(lines)
    (OUT / f"stability_{args.tag}.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
