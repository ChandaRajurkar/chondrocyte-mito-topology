"""Figure 12: single-cell crop protocols, cropping ablation, context leakage,
and single-cell QC. Every number is read from the project's result files.

Output: output/figures/fig12_crop_protocol_leakage_qc.png
"""
import numpy as np
import pandas as pd
from PIL import Image

from common import (ART, BLUE, ORANGE, AQUA, COND_COLOR, CONDS, CROPS, CVS,
                    GPU, INK2, LABELS, panel_label, parse_stability, save, plt)

res = pd.read_csv(CVS / "results.csv").set_index("variant")
qc = pd.read_csv(CVS / "canonical_qc.csv")
cp = pd.read_csv(GPU / "cellpose_crosscheck.csv")
st_v2 = parse_stability(GPU / "stability_v2.txt")
st_un = parse_stability(GPU / "stability_unmasked.txt")

fig = plt.figure(figsize=(7.4, 8.6))
gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 1, 1], hspace=0.55, wspace=0.44)

# ---------------- A: the same cells under each crop protocol ---------------
axA = fig.add_subplot(gs[0, :])
examples = [("DMSO", "DMSO/Snap-1815-Image Export-42_cell4.png"),
            ("TNFa", "TNFa/Snap-1701-Image Export-06_cell7.png"),
            ("bgal", "bgal/Snap-1904-Image Export-42_cell2.png")]
variants = [("legacy v1\n128→64 px", "crops"),
            ("unmasked\n256 px", "crop_variants/unmasked"),
            ("soft mask\nbg ×0.25", "crop_variants/softmask"),
            ("hard mask\n(primary)", "crops_v2")]
W = 256
has_crops = all((CROPS / d / rel).exists() for _, rel in examples for _, d in variants)
if has_crops:
    grid = np.zeros((len(examples) * W, len(variants) * W, 3), np.uint8)
    for i, (cond, rel) in enumerate(examples):
        for j, (_, d) in enumerate(variants):
            im = Image.open(CROPS / d / rel).convert("RGB").resize((W, W), Image.NEAREST)
            grid[i * W:(i + 1) * W, j * W:(j + 1) * W] = np.asarray(im)
    axA.imshow(grid, interpolation="nearest")
    axA.set_xticks([])
    for j, (lab, _) in enumerate(variants):
        axA.text(W * (j + 0.5), -8, lab, ha="center", va="bottom", fontsize=6.0, color=INK2)
    axA.set_yticks([W * (i + 0.5) for i in range(len(examples))],
                   [LABELS[c] for c, _ in examples], fontsize=7.5)
    axA.set_ylim(len(examples) * W - 0.5, -0.5)
    for i, (cond, _) in enumerate(examples):
        axA.get_yticklabels()[i].set_color(COND_COLOR[cond])
    for j in range(1, len(variants)):
        axA.axvline(j * W - 0.5, color="white", lw=1.2)
    for i in range(1, len(examples)):
        axA.axhline(i * W - 0.5, color="white", lw=1.2)
    for s in axA.spines.values():
        s.set_visible(False)
    axA.tick_params(length=0)
else:
    axA.set_xlim(0, len(variants)); axA.set_ylim(0, len(examples))
    for i, (cond, rel) in enumerate(examples[::-1]):
        for j, (lab, _) in enumerate(variants):
            axA.add_patch(plt.Rectangle((j + 0.04, i + 0.08), 0.92, 0.84,
                                        fc="#f7f6f2", ec=COND_COLOR[cond], lw=1.0))
            axA.text(j + 0.5, i + 0.5, f"{LABELS[cond]}\n{rel.split('_')[-1].replace('.png','')}",
                     ha="center", va="center", fontsize=6.2, color=INK2)
    for j, (lab, _) in enumerate(variants):
        axA.text(j + 0.5, len(examples) + 0.05, lab, ha="center", va="bottom", fontsize=6.0, color=INK2)
    axA.text(len(variants) / 2, -0.18,
             "Single-cell crop images omitted from public repo; extract from raw TIFFs via changed_architecture.make_crops_v2",
             ha="center", va="top", fontsize=6.0, color=INK2, style="italic")
    axA.set_xticks([]); axA.set_yticks([])
    for s in axA.spines.values():
        s.set_visible(False)
axA.set_title("Same canonical cells under each crop protocol (R = PK Mito Red, G = Hoechst, B = DIC)",
              loc="center", fontsize=8, pad=26)
panel_label(axA, "a", x=-0.08, y=1.0)

# ---------------- B: CNN-probe cropping ablation ---------------------------
axB = fig.add_subplot(gs[1, 0])
order = ["unmasked", "v1_legacy", "softmask", "hardmask", "mask4ch"]
names = ["unmasked", "legacy v1", "soft\nmask", "hard mask\n(primary)", "mask as\n4th ch."]
x = np.arange(len(order)); w = 0.38
acc = res.loc[order, "oof_acc"].values; bf = res.loc[order, "bgal_f1"].values
axB.bar(x - w / 2 - 0.01, acc, w, color=BLUE, label="5-class OOF accuracy")
axB.bar(x + w / 2 + 0.01, bf, w, color=ORANGE, label="SA-β-gal F1")
for xi, a, b in zip(x, acc, bf):
    axB.text(xi - w / 2 - 0.01, a + 0.02, f"{a:.2f}", ha="center", fontsize=6.3)
    axB.text(xi + w / 2 + 0.01, b + 0.02, f"{b:.2f}", ha="center", fontsize=6.3)
axB.set_xticks(x, names, fontsize=6.5)
axB.set_ylim(0, 1.3); axB.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
axB.set_ylabel("score")
axB.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.3)
axB.set_title("Cropping ablation, CNN probe (5-fold OOF)", loc="left", fontsize=8)
panel_label(axB, "b", x=-0.10)

# ---------------- C: ViT-B/16 by protocol, field-bootstrap CI -------------
axC = fig.add_subplot(gs[1, 1])
vit_un = st_un["vit"]; vit_v2 = st_v2["vit"]


def oof_point(tag):
    import re
    txt = (GPU / tag / "vit_report.txt").read_text()
    return float(re.search(r"OOF accuracy ([\d.]+)", txt).group(1))


rows = [("unmasked", vit_un[0], vit_un[1], vit_un[2]),
        ("soft mask", oof_point("vit_softmask"), None, None),
        ("hard mask (primary)", vit_v2[0], vit_v2[1], vit_v2[2]),
        ("hard mask, QC-passed\n(n = 1,003)", oof_point("vit_v2_qc"), None, None)]
y = np.arange(len(rows))[::-1]
for yi, (nm, m, lo, hi) in zip(y, rows):
    if lo is not None:
        axC.plot([lo, hi], [yi, yi], color=BLUE, lw=1.6, solid_capstyle="round")
    axC.plot(m, yi, "o", color=BLUE, ms=6, mec="white", mew=0.8)
    axC.text(m, yi + 0.25, f"{m:.3f}", ha="center", fontsize=6.5)
axC.set_yticks(y, [r[0] for r in rows], fontsize=6.8)
axC.set_ylim(-0.7, 3.5); axC.set_xlim(0.55, 0.78)
axC.set_xlabel("5-class OOF accuracy (ViT-B/16, 95% field-bootstrap CI)")
axC.annotate("", xy=(vit_v2[0], 2.45), xytext=(vit_un[0], 2.45),
             arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.9))
axC.text((vit_v2[0] + vit_un[0]) / 2, 2.6,
         f"context leakage ≈ {100 * (vit_un[0] - vit_v2[0]):.1f} pts",
         ha="center", fontsize=6.6, color=INK2)
axC.set_title("ViT-B/16 by crop protocol", loc="left", fontsize=8)
panel_label(axC, "c", x=-0.10)

# ---------------- D: QC flags per condition --------------------------------
axD = fig.add_subplot(gs[2, 0])
g = qc.groupby("condition")
fused = 100 * g["flag_fused_nucleus"].mean().loc[CONDS]
solid = 100 * g["flag_low_solidity"].mean().loc[CONDS]
x = np.arange(len(CONDS))
axD.bar(x, fused, 0.55, color=BLUE, label="fused-nucleus candidate")
axD.bar(x, solid, 0.55, bottom=fused, color=ORANGE, edgecolor="white",
        linewidth=1, label="low nuclear solidity")
for xi, c in zip(x, CONDS):
    p = 100 * g["qc_single"].mean().loc[c]
    axD.text(xi, fused[c] + solid[c] + 0.25, f"pass\n{p:.1f}%", ha="center",
             fontsize=6.2, color=INK2)
axD.set_xticks(x, [LABELS[c] for c in CONDS], fontsize=7)
axD.set_ylim(0, 9.5); axD.set_ylabel("% of cells flagged")
axD.legend(frameon=False, loc="upper right", fontsize=6.3)
axD.set_title("Single-cell merge QC flags by condition", loc="left", fontsize=8)
panel_label(axD, "d", x=-0.10)

# ---------------- E: Cellpose adjudication ---------------------------------
axE = fig.add_subplot(gs[2, 1])
ct = pd.crosstab(cp.condition, cp.verdict).reindex(CONDS).fillna(0)
ct = 100 * ct.div(ct.sum(1), axis=0)
cats = [("single", "single cell (agreement)", "#9ec5f4"),
        ("multinucleated_candidate", "multinucleated candidate", AQUA),
        ("merge_split_by_cellpose", "merge (split by Cellpose)", ORANGE),
        ("no_cellpose_cell", "no matching Cellpose cell", "#d9d8d3")]
bottom = np.zeros(len(CONDS))
for key, lab, col in cats:
    v = ct[key].values if key in ct else np.zeros(len(CONDS))
    axE.bar(x, v, 0.55, bottom=bottom, color=col, edgecolor="white",
            linewidth=1, label=lab)
    bottom += v
for xi, c in zip(x, CONDS):
    n_m = int(cp[(cp.condition == c) & (cp.verdict == "multinucleated_candidate")].shape[0])
    n_s = int(cp[(cp.condition == c) & (cp.verdict == "merge_split_by_cellpose")].shape[0])
    axE.text(xi, 101, f"{n_m} / {n_s}", ha="center", fontsize=6.2, color=INK2)
axE.set_xticks(x, [LABELS[c] for c in CONDS], fontsize=7)
axE.set_ylim(0, 112); axE.set_ylabel("% of canonical cells")
axE.legend(frameon=False, fontsize=5.9, loc="lower left", ncol=1,
           bbox_to_anchor=(0.0, -0.62))
axE.set_title("Cellpose adjudication (counts: multinucleated / merge)",
              loc="left", fontsize=8)
panel_label(axE, "e", x=-0.10)

save(fig, "fig12_crop_protocol_leakage_qc.png")
