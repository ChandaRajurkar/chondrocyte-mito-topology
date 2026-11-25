"""Analyses requested by the 2026-10-11 round of manuscript comments.
Writes output/review_response/*.csv and prints a summary used in the
response-to-comments document. All inputs are saved tables / predictions."""
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output" / "review_response"; OUT.mkdir(parents=True, exist_ok=True)
GPU = ROOT / "results" / "gpu"
CONDS = ["DMSO", "IL13", "TNFa", "H2o2", "bgal"]
rng = np.random.default_rng(980)
log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.append(s)

_can_p = ROOT / "changed_architecture/output/governance/features_with_folds.csv"
_pipe_p = ROOT / "output/features/single_cell_features.csv"
can = pd.read_csv(_can_p if _can_p.exists() else DATA / "features_with_folds.csv")
pipe = pd.read_csv(_pipe_p if _pipe_p.exists() else DATA / "single_cell_features.csv")
say("## 1. feature inventory")
for name, df in [("pipeline single_cell_features.csv", pipe), ("canonical features_with_folds.csv", can)]:
    feats = [c for c in df.columns if c.startswith(("nuc_", "cell_", "mito_", "graph_", "spatial_")) and c != "cell_id"]
    cnt = {p: sum(c.startswith(p) for c in feats) for p in ("nuc_", "cell_", "mito_", "graph_", "spatial_")}
    say(name, "n_features", len(feats), cnt)
    say("   ", sorted(feats))

say("\n## 2. cell-level vs field-level means (DMSO, bgal, pooled senescence)")
keys = {"graph_n_components": "components", "graph_efficiency": "efficiency",
        "graph_small_world_sigma": "sigma_ER", "spatial_perinuclear_density": "perinuc_density",
        "graph_largest_component_frac": "LCC_frac", "mito_count": "mito_count"}
rows = []
for name, df in [("pipeline_1055", pipe), ("canonical_1054", can)]:
    for k, lab in keys.items():
        if k not in df: continue
        for c in CONDS:
            d = df[df.condition == c]
            fm = d.groupby("field")[k].mean()
            rows.append(dict(table=name, metric=lab, condition=c, cell_mean=d[k].mean(),
                             cell_median=d[k].median(), field_mean=fm.mean(), n_cells=len(d), n_fields=len(fm)))
        sen = df[df.condition.isin(["H2o2", "bgal"])]
        rows.append(dict(table=name, metric=lab, condition="senescence_pooled", cell_mean=sen[k].mean(),
                         cell_median=sen[k].median(), field_mean=sen.groupby("field")[k].mean().mean(),
                         n_cells=len(sen), n_fields=sen.field.nunique()))
pd.DataFrame(rows).to_csv(OUT / "cell_vs_field_means.csv", index=False)
say(pd.DataFrame(rows).query("condition in ['DMSO','bgal','senescence_pooled']").round(3).to_string())

say("\n## 3. size/density-adjusted topology (canonical cells with >=6 LCC nodes for sigma)")
g = can.dropna(subset=["graph_n_nodes", "graph_mean_degree"]).copy()
g["log_nodes"] = np.log(g.graph_n_nodes.clip(lower=1))
import statsmodels.formula.api as smf
adj_rows = []
for m in ["graph_efficiency", "graph_small_world_sigma", "graph_sigma_rewired", "graph_largest_component_frac",
          "graph_n_components", "graph_modularity"]:
    d = g.dropna(subset=[m])
    raw = smf.ols(f"{m} ~ C(condition, Treatment('DMSO'))", d).fit(cov_type="cluster", cov_kwds={"groups": d.field})
    adj = smf.ols(f"{m} ~ C(condition, Treatment('DMSO')) + log_nodes + graph_mean_degree", d).fit(
        cov_type="cluster", cov_kwds={"groups": d.field})
    for c in ["IL13", "TNFa", "H2o2", "bgal"]:
        key = f"C(condition, Treatment('DMSO'))[T.{c}]"
        adj_rows.append(dict(metric=m, condition=c, raw_diff=raw.params[key], raw_p=raw.pvalues[key],
                             adj_diff=adj.params[key], adj_p=adj.pvalues[key],
                             adj_ci_lo=adj.conf_int().loc[key, 0], adj_ci_hi=adj.conf_int().loc[key, 1],
                             dmso_mean=d[d.condition == "DMSO"][m].mean(), n=len(d)))
adj = pd.DataFrame(adj_rows); adj.to_csv(OUT / "size_adjusted_topology.csv", index=False)
say(adj.round(4).to_string())

say("\n## 3b. node-count-matched comparison bgal vs DMSO (quintile bins of n_nodes, pooled)")
d = g[g.condition.isin(["DMSO", "bgal"])].copy()
d["bin"] = pd.qcut(d.graph_n_nodes, 5, labels=False, duplicates="drop")
mrows = []
for m in ["graph_efficiency", "graph_small_world_sigma", "graph_sigma_rewired", "graph_largest_component_frac",
          "graph_n_components"]:
    diffs, ws = [], []
    for b, sub in d.groupby("bin"):
        a, c = sub[sub.condition == "bgal"][m].dropna(), sub[sub.condition == "DMSO"][m].dropna()
        if len(a) >= 5 and len(c) >= 5:
            diffs.append(a.median() - c.median()); ws.append(min(len(a), len(c)))
            mrows.append(dict(metric=m, bin=b, n_bgal=len(a), n_dmso=len(c), nodes_range=f"{sub.graph_n_nodes.min():.0f}-{sub.graph_n_nodes.max():.0f}",
                              median_bgal=a.median(), median_dmso=c.median(),
                              mwu_p=stats.mannwhitneyu(a, c).pvalue))
    say(m, "bins with both groups:", len(diffs), "weighted median diff:", round(np.average(diffs, weights=ws), 4) if diffs else None)
pd.DataFrame(mrows).to_csv(OUT / "node_matched_bgal_vs_dmso.csv", index=False)
say(pd.DataFrame(mrows).round(4).to_string())

say("\n## 4. per-arm field-level comparisons vs DMSO (Mann-Whitney on per-field means, Cliff's delta)")
def cliffs(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (np.sum(a[:, None] > b[None, :]) - np.sum(a[:, None] < b[None, :])) / (len(a) * len(b))
arm_rows = []
metrics6 = ["graph_largest_component_frac", "graph_n_components", "graph_mean_degree",
            "graph_clustering_coeff" if "graph_clustering_coeff" in can else "graph_clustering",
            "graph_efficiency", "graph_modularity"]
metrics6 = [m for m in metrics6 if m in can]
fm = can.groupby(["condition", "field"])[metrics6].mean().reset_index()
for m in metrics6:
    base = fm[fm.condition == "DMSO"][m].dropna()
    for c in ["IL13", "TNFa", "H2o2", "bgal"]:
        x = fm[fm.condition == c][m].dropna()
        arm_rows.append(dict(metric=m, condition=c, n_fields=len(x), field_mean=x.mean(), dmso_field_mean=base.mean(),
                             mwu_p=stats.mannwhitneyu(x, base).pvalue, cliffs_delta=cliffs(x, base)))
arm = pd.DataFrame(arm_rows)
arm["p_bonf"] = (arm.mwu_p * len(arm)).clip(upper=1)
arm.to_csv(OUT / "per_arm_field_level.csv", index=False)
say(arm.round(4).to_string())

say("\n## 5. field-clustered paired bootstrap of accuracy differences (2000 field resamples)")
def ld(tag, m):
    z = np.load(GPU / tag / f"{m}_predictions.npz", allow_pickle=True)
    return z["true5"], z["pred5"], z["field"]
def paired_boot(a, b, n=2000):
    ya, pa, fa = a; yb, pb, fb = b
    assert (fa == fb).all() and (ya == yb).all()
    fields = np.unique(fa); idx = {f: np.where(fa == f)[0] for f in fields}
    ca, cb = (pa == ya).astype(float), (pb == yb).astype(float)
    diffs = []
    for _ in range(n):
        pick = rng.choice(fields, len(fields), replace=True)
        ii = np.concatenate([idx[f] for f in pick])
        diffs.append(ca[ii].mean() - cb[ii].mean())
    diffs = np.array(diffs)
    return ca.mean() - cb.mean(), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), (diffs <= 0).mean()
vit, res, mam = ld("vit_v2", "vit"), ld("resnet18_v2", "resnet18"), ld("mamba_v2", "mamba")
unm, soft = ld("vit_unmasked", "vit"), ld("vit_softmask", "vit")
for name, a, b in [("ViT - ResNet18 (v2)", vit, res), ("ViT - Mamba (v2)", vit, mam),
                   ("ViT unmasked - masked", unm, vit), ("ViT softmask - masked", soft, vit),
                   ("ViT unmasked - softmask", unm, soft)]:
    d_, lo, hi, p = paired_boot(a, b)
    say(f"{name}: diff {d_:+.3f}  95% field-bootstrap CI [{lo:+.3f}, {hi:+.3f}]  P(diff<=0)={p:.3f}")
# field-level paired sign test / Wilcoxon on per-field accuracy
def field_wilcoxon(a, b):
    ya, pa, fa = a; yb, pb, fb = b
    df_ = pd.DataFrame(dict(f=fa, a=(pa == ya), b=(pb == yb))).groupby("f").mean()
    return stats.wilcoxon(df_.a, df_.b).pvalue, len(df_)
for name, a, b in [("ViT vs ResNet18", vit, res), ("ViT masked vs unmasked", vit, unm)]:
    p, nf = field_wilcoxon(a, b); say(f"  field-level Wilcoxon {name}: p={p:.4f} over {nf} fields")

say("\n## 6. field-bootstrap CIs for all ViT runs + n")
def boot_ci(y, p, f, n=2000):
    fields = np.unique(f); idx = {x: np.where(f == x)[0] for x in fields}; acc = []
    for _ in range(n):
        pick = rng.choice(fields, len(fields), replace=True); ii = np.concatenate([idx[x] for x in pick])
        acc.append((y[ii] == p[ii]).mean())
    return np.percentile(acc, 2.5), np.percentile(acc, 97.5)
for tag, m in [("vit_v2", "vit"), ("resnet18_v2", "resnet18"), ("mamba_v2", "mamba"), ("vit_softmask", "vit"),
               ("vit_unmasked", "vit"), ("vit_v2_qc", "vit")]:
    y, p, f = ld(tag, m); lo, hi = boot_ci(y, p, f)
    say(f"{tag}: n={len(y)} acc={accuracy_score(y, p):.3f} CI [{lo:.3f}, {hi:.3f}] bgalF1={f1_score(y==4,p==4):.3f}")

say("\n## 7. duplicate TNF-a export sensitivity (drop Snap-1696-Image Export-02)")
man = pd.read_csv(DATA / "canonical_manifest_v2.csv")
dup = man.field.str.contains("Snap-1696-Image Export-02").values
say("duplicate cells in canonical set:", int(dup.sum()), "| fields present:",
    sorted(man.field[man.field.str.contains("Snap-1696")].unique()))
for tag, m in [("vit_v2", "vit"), ("resnet18_v2", "resnet18"), ("vit_unmasked", "vit")]:
    y, p, f = ld(tag, m)
    keep = ~np.isin(f, man.field[dup].unique())
    say(f"{tag}: all {accuracy_score(y,p):.4f}  without duplicate field {accuracy_score(y[keep],p[keep]):.4f} (n={keep.sum()})")

say("\n## 8. QC pass rates by condition, chi-square")
qc = pd.read_csv(ROOT / "crop_variants_study/canonical_qc.csv")
ct = pd.crosstab(qc.condition, qc.qc_single).loc[CONDS]
chi2, pchi, _, _ = stats.chi2_contingency(ct)
say(ct.to_string()); say(f"chi2={chi2:.2f} p={pchi:.3f}")
for c in CONDS:
    k, n = int(ct.loc[c, True]), int(ct.loc[c].sum())
    lo, hi = stats.beta.ppf([0.025, 0.975], [k + 0.5, k + 0.5], [n - k + 0.5, n - k + 0.5])
    say(f"  {c}: pass {k}/{n} = {100*k/n:.1f}% [{100*lo:.1f}, {100*hi:.1f}]")

say("\n## 9. correlation of graph/spatial features with object-level morphometry (Spearman, canonical)")
morph = [c for c in can.columns if c.startswith("mito_") and "glcm" not in c]
gs_ = [c for c in can.columns if c.startswith(("graph_", "spatial_"))]
cr = can[morph + gs_].corr(method="spearman")
rows = [dict(feature=f, best_morph=cr.loc[f, morph].abs().idxmax(), abs_rho=cr.loc[f, morph].abs().max()) for f in gs_]
cc = pd.DataFrame(rows).sort_values("abs_rho", ascending=False); cc.to_csv(OUT / "graph_vs_morphometry_corr.csv", index=False)
say(cc.round(3).to_string())
say("median |rho| of graph/spatial features with closest morphometric feature:", round(cc.abs_rho.median(), 3))

say("\n## 10. fold-wise RF: classical vs all-fused on canonical folds (graph-eligible cells)")
feats = [c for c in can.columns if c.startswith(("nuc_", "cell_", "mito_", "graph_", "spatial_")) and c != "cell_id"]
classical = [c for c in feats if not c.startswith(("graph_", "spatial_"))]
elig = can.dropna(subset=["graph_n_nodes"]).reset_index(drop=True)
y = elig.condition.map({c: i for i, c in enumerate(CONDS)}).values
def fold_acc(cols):
    X = elig[cols].fillna(elig[cols].median()).values; accs = []
    for k in range(5):
        tr = elig.fold.values != k
        rf = RandomForestClassifier(500, class_weight="balanced", random_state=980, n_jobs=-1).fit(X[tr], y[tr])
        accs.append(accuracy_score(y[~tr], rf.predict(X[~tr])))
    return np.array(accs)
a_cl, a_all = fold_acc(classical), fold_acc(feats)
say("classical per fold", a_cl.round(3), "mean", a_cl.mean().round(3))
say("all fused per fold", a_all.round(3), "mean", a_all.mean().round(3))
say("paired diff (fused-classical) per fold", (a_all - a_cl).round(3), "mean", (a_all - a_cl).mean().round(3),
    "paired t p=", round(stats.ttest_rel(a_all, a_cl).pvalue, 3))

say("\n## 11. Hoechst mean intensity per condition (cell-level, pipeline table)")
say(pipe.groupby("condition")["nuc_mean_intensity"].agg(["mean", "median"]).round(1).to_string())

say("\n## 12. single-feature AUC bgal vs rest with field-bootstrap CI (canonical)")
for feat in ["mito_fragmentation_index", "spatial_perinuclear_density", "graph_efficiency", "mito_intensity_proxy",
             "graph_n_nodes"]:
    d = can.dropna(subset=[feat]); yb = (d.condition == "bgal").astype(int).values; x = d[feat].values; f = d.field.values
    auc = roc_auc_score(yb, x); auc = max(auc, 1 - auc)
    fields = np.unique(f); idx = {z: np.where(f == z)[0] for z in fields}; bs = []
    for _ in range(1000):
        ii = np.concatenate([idx[z] for z in rng.choice(fields, len(fields), replace=True)])
        if yb[ii].min() == yb[ii].max(): continue
        a = roc_auc_score(yb[ii], x[ii]); bs.append(max(a, 1 - a))
    say(f"{feat}: AUC {auc:.3f} [{np.percentile(bs,2.5):.3f}, {np.percentile(bs,97.5):.3f}]")

say("\n## 13. graph-eligibility counts")
say("canonical cells with graph_n_nodes>=3:", int((can.graph_n_nodes >= 3).sum()), "of", len(can))
say("pipeline cells with graph_n_nodes>=3:", int((pipe.graph_n_nodes >= 3).sum()) if "graph_n_nodes" in pipe else "n/a", "of", len(pipe))

(OUT / "summary.md").write_text("\n".join(log), encoding="utf-8")
print("\nwritten", OUT)
