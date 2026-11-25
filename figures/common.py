"""Shared settings for the final manuscript figures (2026-10-11).

Palette: validated categorical slots (dataviz reference palette, light mode,
adjacent-pair CVD dE >= 8). Condition order is fixed and never cycled.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "figures"
ART = OUT
DATA = ROOT / "data"
GPU = ROOT / "results" / "gpu"
GPU_V1 = ROOT / "results" / "gpu_v1"
CROPS = DATA
CVS = ROOT / "crop_variants_study"

CONDS = ["DMSO", "IL13", "TNFa", "H2o2", "bgal"]
LABELS = {"DMSO": "DMSO", "IL13": "IL-13", "TNFa": "TNF-α", "H2o2": "H₂O₂",
          "bgal": "SA-β-gal"}
COND_COLOR = {"DMSO": "#2a78d6", "IL13": "#eb6834", "TNFa": "#1baf7a",
              "H2o2": "#eda100", "bgal": "#e87ba4"}
GROUP_COLOR = {"control": "#2a78d6", "inflammation": "#eb6834",
               "senescence": "#e87ba4"}
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
DPI = 600

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
    "axes.titleweight": "bold", "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": INK2, "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK,
    "axes.titlecolor": INK, "figure.dpi": 110, "savefig.facecolor": "white",
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", OUT / name)


def panel_label(ax, letter, x=-0.12, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="bottom", ha="left", color=INK)


def parse_stability(path):
    """-> {model: (acc, lo, hi, macro_f1, bgal_f1)} from stability_*.txt."""
    import re
    out = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"(\w+)\s+OOF acc ([\d.]+) \[95% CI ([\d.]+), ([\d.]+)\]"
                     r"\s+macro-F1 ([\d.]+)\s+bgal F1 ([\d.]+)", line)
        if m:
            out[m.group(1)] = tuple(float(m.group(i)) for i in range(2, 7))
    return out


def field_bootstrap_ci(y, p, field, n=2000, seed=980):
    """Field-cluster bootstrap 95% CI of accuracy (resample fields)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    fields = np.unique(field)
    idx = {f: np.where(field == f)[0] for f in fields}
    accs = []
    for _ in range(n):
        pick = rng.choice(fields, len(fields), replace=True)
        ii = np.concatenate([idx[f] for f in pick])
        accs.append((y[ii] == p[ii]).mean())
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))
