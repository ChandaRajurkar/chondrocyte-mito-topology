"""Figure 11: single-cell senescence score (binary inflammation-vs-senescence
model), rebuilt from output/senescence/senescence_scores.csv.

Output: output/figures/fig11_senescence_score.png
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from common import (COND_COLOR, CONDS, DATA, GRID, INK2, LABELS, ROOT, panel_label,
                    save, plt)

_sen_path = ROOT / "output" / "senescence" / "senescence_scores.csv"
df = pd.read_csv(_sen_path if _sen_path.exists() else DATA / "senescence_scores.csv")
THR = 0.5
fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.6), gridspec_kw=dict(wspace=0.52))

# A: score distributions
ax = axes[0]
rng = np.random.default_rng(980)
for i, c in enumerate(CONDS):
    s = df[df.condition == c]["senescence_score"].values
    v = ax.violinplot([s], positions=[i], widths=0.8, showextrema=False)
    for b in v["bodies"]:
        b.set_facecolor(COND_COLOR[c]); b.set_alpha(0.35); b.set_edgecolor("none")
    ax.scatter(i + rng.uniform(-0.18, 0.18, len(s)), s, s=2.5, color=COND_COLOR[c],
               alpha=0.45, linewidths=0)
    ax.hlines(np.median(s), i - 0.3, i + 0.3, color="#0b0b0b", lw=1.2)
ax.axhline(THR, color=INK2, lw=0.8, ls=":")
ax.text(4.45, THR + 0.02, "threshold 0.5", fontsize=6, color=INK2, ha="right")
ax.set_xticks(range(5), [LABELS[c] for c in CONDS], fontsize=6.3, rotation=25)
ax.set_ylabel("senescence score  P(senescence)")
ax.set_ylim(-0.02, 1.02)
ax.set_title("Per-cell score by condition", loc="left", fontsize=8)
panel_label(ax, "a", x=-0.22)

# B: fraction senescent-like with field bootstrap CI
ax = axes[1]
frac, lo, hi = [], [], []
for c in CONDS:
    sub = df[df.condition == c]
    per_field = sub.groupby("field")["senescence_score"].apply(lambda s: (s > THR).mean())
    frac.append(100 * (sub.senescence_score > THR).mean())
    boots = [100 * rng.choice(per_field.values, len(per_field), replace=True).mean()
             for _ in range(2000)]
    lo.append(np.percentile(boots, 2.5)); hi.append(np.percentile(boots, 97.5))
x = np.arange(5)
ax.bar(x, frac, 0.6, color=[COND_COLOR[c] for c in CONDS])
ax.errorbar(x, frac, yerr=[np.array(frac) - lo, np.array(hi) - frac], fmt="none",
            ecolor="#0b0b0b", elinewidth=0.9, capsize=2)
for xi, f, h in zip(x, frac, hi):
    ax.text(xi, h + 2, f"{f:.0f}%", ha="center", fontsize=6.5)
ax.set_xticks(x, [LABELS[c] for c in CONDS], fontsize=6.3, rotation=25)
ax.set_ylabel("% cells senescent-like (score > 0.5)")
ax.set_ylim(0, 110)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.set_title("Senescence burden (field CI)", loc="left", fontsize=8)
panel_label(ax, "b", x=-0.22)

# C: ROC, inflammation vs senescence (OOF scores of the trained conditions)
ax = axes[2]
m = df.group.isin(["inflammation", "senescence"])
yb = (df.loc[m, "group"] == "senescence").astype(int).values
sc = df.loc[m, "senescence_score"].values
auc = roc_auc_score(yb, sc)
fpr, tpr, _ = roc_curve(yb, sc)
ax.plot(fpr, tpr, color="#2a78d6", lw=1.8, label=f"AUC = {auc:.3f}")
ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=":")
ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.legend(frameon=False, loc="lower right", fontsize=7)
ax.set_title("Inflammation vs senescence", loc="left", fontsize=8)
panel_label(ax, "c", x=-0.18)
print("AUC", auc, "fractions", dict(zip(CONDS, np.round(frac, 1))))

save(fig, "fig11_senescence_score.png")
