"""
Publication figure: comparison of all models (field-grouped).

    python -m pipeline.model_comparison_fig

Saves output/figures/model_comparison.png (600 dpi).
Numbers are the verified field-grouped results from this study.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from . import config as C

OUT = C.OUTPUT / "figures"

# (model, input type, 5-class acc, senescence/bgal F1)
MODELS = [
    ("Random Forest\n(features)",        "features", 0.54, 0.82),
    ("Vision-Mamba\n(cell images)",      "image",    0.65, 0.92),
    ("CNN\n(cell images)",               "image",    0.66, 0.88),
    ("ResNet18 scratch\n(cell images)",  "image",    0.58, 0.82),
    ("ResNet18 TL\n(cell images)",       "image",    0.66, 0.90),
    ("ViT-B/16 TL\n(cell images)",       "image",    0.71, 0.93),
]
CHANCE = 0.20


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.sort(key=lambda m: m[2])                      # ascending by accuracy
    names = [m[0] for m in MODELS]
    acc = [m[2] for m in MODELS]
    f1 = [m[3] for m in MODELS]
    colors = ["#5CA66B" if m[1] == "features" else "#4C86C6" for m in MODELS]
    best = int(np.argmax(acc))
    colors[best] = "#E0A33C"                              # highlight best

    fig, ax = plt.subplots(figsize=(11, 6.2))
    y = np.arange(len(names))
    ax.set_ylim(-1.1, len(names) - 0.4)
    bars = ax.barh(y, acc, color=colors, edgecolor="#22303c", height=0.62, zorder=3)
    ax.axvline(CHANCE, ls="--", color="#888", lw=1.5, zorder=2)
    ax.text(CHANCE, -0.85, "chance = 0.20", color="#666", fontsize=9,
            ha="center", va="center")

    for i, (b, a, ff) in enumerate(zip(bars, acc, f1)):
        lab = f"{a:.2f}  ★ best" if i == best else f"{a:.2f}"
        ax.text(a + 0.012, i, lab, va="center", fontsize=11, weight="bold",
                color="#B8780F" if i == best else "black")
        ax.text(0.015, i, f"senescence F1 {ff:.2f}", va="center", fontsize=8.5,
                color="white", zorder=4)

    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=10)
    ax.set_xlim(0, 0.85); ax.set_xlabel("5-class accuracy (field-grouped CV)", fontsize=11)
    ax.set_title("Model comparison — chondrocyte cell-state classification\n"
                 "(green = engineered features · blue = single-cell images · "
                 "n = 1, within-experiment)", fontsize=12, weight="bold", pad=16)
    ax.grid(axis="x", alpha=0.25, zorder=0)
    fig.subplots_adjust(top=0.86)
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {OUT / 'model_comparison.png'}")


if __name__ == "__main__":
    main()
