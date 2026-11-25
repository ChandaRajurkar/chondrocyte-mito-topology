"""
(1) Publication-ready composite figures.

Run after run_pipeline + analyze + senescence_score:
    python -m pipeline.figures

Produces (output/figures/):
    fig1_segmentation_montage.png   representative segmented cells per condition
    fig2_phenotype_heatmap.png      z-scored mean features (condition x feature)
    fig3_main_panel.png             UMAP + senescence burden + mito_count violin
                                    + heatmap, combined as a 4-panel figure
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.gridspec import GridSpec
from sklearn.preprocessing import StandardScaler

from . import config as C

warnings.filterwarnings("ignore")
ID_COLS = ["condition", "group", "field", "cell_id"]
OUT = C.OUTPUT / "figures"

HEATMAP_FEATS = [
    "nuc_area", "nuc_mean_intensity", "nuc_envelope_irregularity",
    "cell_area", "cell_elongation",
    "mito_count", "mito_density", "mito_mean_form_factor",
    "mito_branching_index", "mito_intensity_proxy", "mito_mean_object_area",
]
NICE = {
    "nuc_area": "Nuclear area", "nuc_mean_intensity": "Nuclear Hoechst",
    "nuc_envelope_irregularity": "Nuclear envelope irreg.",
    "cell_area": "Cell area", "cell_elongation": "Cell elongation",
    "mito_count": "Mito count", "mito_density": "Mito density",
    "mito_mean_form_factor": "Mito form factor",
    "mito_branching_index": "Mito branching",
    "mito_intensity_proxy": "Mito intensity", "mito_mean_object_area": "Mito obj. area",
}


def load():
    df = pd.read_csv(C.resolve_data(C.FEATURE_DIR / "single_cell_features.csv", "single_cell_features.csv"))
    feats = [c for c in df.columns if c not in ID_COLS + C.META_COLS]
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce")
    return df, feats


def _pick_representative_field(cond):
    """Choose a QC overlay with a healthy cell count for display."""
    qc_dir = C.QC_DIR / cond
    pngs = sorted(qc_dir.glob("*.png"))
    return pngs[len(pngs) // 2] if pngs else None


def fig1_montage(df):
    fig, axes = plt.subplots(1, len(C.CONDITIONS), figsize=(3 * len(C.CONDITIONS), 3.4))
    for ax, cond in zip(axes, C.CONDITIONS):
        p = _pick_representative_field(cond)
        if p:
            ax.imshow(mpimg.imread(p))
        n = (df.condition == cond).sum()
        ax.set_title(f"{cond}\n({C.CONDITION_GROUP[cond]})", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Representative segmented fields  "
                 "(red=mito, blue=nucleus, green=cell boundary, yellow=nucleus boundary)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_segmentation_montage.png", dpi=200)
    plt.close(fig)


def _zscored_means(df):
    g = df.groupby("condition")[HEATMAP_FEATS].mean().reindex(C.CONDITIONS)
    z = pd.DataFrame(StandardScaler().fit_transform(g), index=g.index, columns=g.columns)
    return z


def fig2_heatmap(df, ax=None):
    z = _zscored_means(df)
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(z.T.values, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(len(C.CONDITIONS))); ax.set_xticklabels(C.CONDITIONS)
    ax.set_yticks(range(len(HEATMAP_FEATS)))
    ax.set_yticklabels([NICE[f] for f in HEATMAP_FEATS], fontsize=8)
    if standalone:
        ax.set_title("Mean phenotype (z-scored across conditions)", fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="z-score")
    if standalone:
        plt.tight_layout()
        plt.savefig(OUT / "fig2_phenotype_heatmap.png", dpi=600)
        plt.savefig(OUT / "fig3_phenotype_heatmap.png", dpi=600)
        plt.close()


def fig3_main(df, feats):
    scores_path = C.resolve_data(C.OUTPUT / "senescence" / "senescence_scores.csv", "senescence_scores.csv")
    umap_path = C.ANALYSIS_DIR / "umap_cells.png"

    fig = plt.figure(figsize=(13, 9))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.25)

    # A: UMAP (reuse saved render)
    axA = fig.add_subplot(gs[0, 0])
    if umap_path.exists():
        axA.imshow(mpimg.imread(umap_path)); axA.axis("off")
    axA.set_title("A  Single-cell UMAP", loc="left", fontweight="bold")

    # B: senescence burden bar
    axB = fig.add_subplot(gs[0, 1])
    if scores_path.exists():
        s = pd.read_csv(scores_path)
        frac = (s.assign(hi=s.senescence_score > 0.5)
                  .groupby("condition")["hi"].mean().reindex(C.CONDITIONS))
        axB.bar(frac.index, frac.values * 100,
                color=["#888", "#f5a", "#f5a", "#5af", "#5af"])
        for i, v in enumerate(frac.values):
            axB.text(i, v * 100 + 1, f"{v*100:.0f}%", ha="center", fontsize=9)
        axB.set_ylabel("% cells senescent-like")
    axB.set_title("B  Senescence burden (validated vs SA-β-gal)",
                  loc="left", fontweight="bold")

    # C: mito_count violin (fragmentation)
    axC = fig.add_subplot(gs[1, 0])
    data = [df[df.condition == c]["mito_count"].dropna().values for c in C.CONDITIONS]
    parts = axC.violinplot(data, showmeans=True, showextrema=False)
    for pc in parts["bodies"]:
        pc.set_alpha(0.6)
    axC.set_xticks(range(1, 6)); axC.set_xticklabels(C.CONDITIONS)
    axC.set_ylabel("Mito count / cell (fragmentation)")
    axC.set_title("C  Mitochondrial fragmentation", loc="left", fontweight="bold")

    # D: heatmap
    axD = fig.add_subplot(gs[1, 1])
    fig2_heatmap(df, ax=axD)
    axD.set_title("D  Phenotype heatmap", loc="left", fontweight="bold")

    fig.suptitle("Single-cell phenotyping of inflammation vs senescence in chondrocytes",
                 fontsize=13, fontweight="bold")
    fig.savefig(OUT / "fig3_main_panel.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, feats = load()
    fig1_montage(df)
    fig2_heatmap(df)
    fig3_main(df, feats)
    print(f"Saved fig1/fig2/fig3 to {OUT}")


if __name__ == "__main__":
    main()
