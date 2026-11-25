"""
Stage 6 — Cluster-aware statistical inference (review A6).

Cells within a field are pseudo-replicates: inference here runs on
FIELD-LEVEL means, with Benjamini-Hochberg FDR across features, Cliff's
delta effect sizes, and bootstrap CIs computed by resampling FIELDS.

Also addresses A7: reports small-world sigma (rewired null) alongside the
largest-component size covariate, so readers can see how much of the sigma
difference tracks network size.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from . import config as C
from . import governance as G

HEADLINE = ["graph_n_components", "graph_efficiency",
            "graph_small_world_sigma", "graph_sigma_rewired",
            "graph_lcc_n_nodes", "spatial_perinuclear_density", "mito_count"]


def _bh_fdr(p):
    """Benjamini-Hochberg adjusted q-values."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def _cliffs_delta(a, b):
    """P(a>b) - P(a<b); a, b 1-D arrays (field-level values)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


def run_stats():
    C.ensure_dirs()
    df = G.load_dataset()
    cols = G.feature_cols(df)
    fl = df.groupby(["condition", "field"])[cols].mean().reset_index()

    rows = []
    for c in cols:
        groups = [fl.loc[fl["condition"] == cond, c].dropna().values
                  for cond in C.CONDITIONS]
        if min(len(g) for g in groups) < 3:
            continue
        try:
            H, p = stats.kruskal(*groups)
        except ValueError:
            continue
        n_tot = sum(len(g) for g in groups)
        eps2 = (H - len(groups) + 1) / (n_tot - len(groups))  # epsilon-squared
        rows.append(dict(
            feature=c, kw_H=H, p_value=p, epsilon_sq=max(eps2, 0),
            cliffs_delta_bgal_vs_DMSO=_cliffs_delta(
                fl.loc[fl["condition"] == "bgal", c],
                fl.loc[fl["condition"] == "DMSO", c]),
            cliffs_delta_bgal_vs_TNFa=_cliffs_delta(
                fl.loc[fl["condition"] == "bgal", c],
                fl.loc[fl["condition"] == "TNFa", c]),
        ))
    st = pd.DataFrame(rows)
    st["q_value_BH"] = _bh_fdr(st["p_value"].values)
    st = st.sort_values("q_value_BH")
    st.to_csv(C.STATS_DIR / "field_level_kw_fdr.csv", index=False)
    print(f"[stats] {len(st)} features tested at FIELD level; "
          f"{(st['q_value_BH'] < 0.05).sum()} significant at q<0.05")

    # bootstrap CIs over fields for headline features
    rng = np.random.RandomState(C.SEED)
    boot_rows = []
    for feat in [f for f in HEADLINE if f in fl.columns]:
        for cond in C.CONDITIONS:
            v = fl.loc[fl["condition"] == cond, feat].dropna().values
            if len(v) < 3:
                continue
            bs = np.array([np.mean(rng.choice(v, len(v), replace=True))
                           for _ in range(C.N_BOOT)])
            boot_rows.append(dict(feature=feat, condition=cond,
                                  field_mean=np.mean(v), n_fields=len(v),
                                  ci_lo=np.percentile(bs, 2.5),
                                  ci_hi=np.percentile(bs, 97.5)))
    bt = pd.DataFrame(boot_rows)
    bt.to_csv(C.STATS_DIR / "headline_bootstrap_cis.csv", index=False)

    # violin figure for the top-6 features by q-value
    top = st.head(6)["feature"].tolist()
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, feat in zip(axes.ravel(), top):
        data = [fl.loc[fl["condition"] == cond, feat].dropna().values
                for cond in C.CONDITIONS]
        ax.violinplot(data, showmedians=True)
        ax.set_xticks(range(1, 6), C.CONDITIONS, rotation=45, fontsize=8)
        q = st.loc[st["feature"] == feat, "q_value_BH"].iloc[0]
        ax.set_title(f"{feat}\nq={q:.2e} (field-level)", fontsize=9)
    fig.suptitle("Top discriminating features — field-level (cluster-aware)")
    fig.tight_layout()
    fig.savefig(C.STATS_DIR / "top_features_field_level.png", dpi=150)
    plt.close(fig)
    return st, bt


if __name__ == "__main__":
    run_stats()
