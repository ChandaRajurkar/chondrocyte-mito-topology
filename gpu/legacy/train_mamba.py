"""
Vision-Mamba classifier on nucleus-anchored single-cell crops — run on GPU.

Input: cell_crops.npz (pre-extracted on the lab PC) with
    X (N,3,224,224) float16  channels = [mito, nucleus, overlay]
    conds, groups, fields
Model: patch-embed -> stack of Mamba (state-space) blocks -> mean-pool ->
classifier. Evaluated with a FIELD-GROUPED hold-out split (cells from one
image never span train & test).

Requires a CUDA GPU (mamba-ssm uses CUDA kernels). See README_MAMBA.md.

    python train_mamba.py                 # 5-class + 3-class, field-grouped
    python train_mamba.py --epochs 60 --depth 6
    python train_mamba.py --focal              # use focal loss for hard classes

Outputs (./mamba_out/):
    mamba_report.txt      accuracy / macro-F1 (5-class & 3-class) + confusion
    mamba_confusion.png
    mamba_predictions.npz
"""
import argparse
import os
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

CONDS = ["DMSO", "IL13", "TNFa", "H2o2", "bgal"]
COND2GROUP = {"DMSO": "control", "IL13": "inflammation", "TNFa": "inflammation",
              "H2o2": "senescence", "bgal": "senescence"}
GROUPS = ["control", "inflammation", "senescence"]
OUT = "mamba_out_masked"


# ----------------------------------------------------------------------
def split_by_field(fields, conds, frac=0.25, seed=0):
    rng = np.random.default_rng(seed)
    test = set()
    for c in CONDS:
        fl = np.unique(fields[conds == c])
        rng.shuffle(fl)
        k = max(1, int(len(fl) * frac))
        test.update(fl[:k])
    te = np.array([f in test for f in fields])
    return ~te, te


class VisionMamba(nn.Module):
    def __init__(self, n_classes, img=224, patch=16, d_model=192, depth=4):
        super().__init__()
        from mamba_ssm import Mamba
        self.patch = nn.Conv2d(3, d_model, patch, patch)
        n_tok = (img // patch) ** 2
        self.pos = nn.Parameter(torch.zeros(1, n_tok, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Mamba(d_model=d_model, d_state=16, d_conv=4, expand=2,
                           use_fast_path=False)
                                     for _ in range(depth)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(0.2),
                                  nn.Linear(d_model, n_classes))

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)     # B, L, D
        x = x + self.pos
        for blk, nm in zip(self.blocks, self.norms):
            x = x + blk(nm(x))                            # residual Mamba block
        return self.head(x.mean(1))                       # mean-pool tokens


def augment(x):
    if np.random.rand() < 0.5:
        x = torch.flip(x, [3])
    if np.random.rand() < 0.5:
        x = torch.flip(x, [2])
    return torch.rot90(x, int(np.random.randint(4)), [2, 3])


class FocalLoss(nn.Module):
    """Focal Loss — down-weights easy examples, focuses on hard ones."""
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()


def train_eval(X, y_idx, tr, te, n_classes, epochs, depth, dev, use_focal=False):
    model = VisionMamba(n_classes, img=224, patch=16, depth=depth).to(dev)
    cnt = np.bincount(y_idx[tr], minlength=n_classes)
    w = torch.tensor((cnt.sum() / (cnt + 1)).astype(np.float32)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = FocalLoss(alpha=w, gamma=2.0) if use_focal else nn.CrossEntropyLoss(weight=w)
    Xtr = torch.from_numpy(X[tr]).float()
    ytr = torch.from_numpy(y_idx[tr]).long()
    bs = 32           # reduced from 64 for larger 224×224 crops (GPU memory)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            xb = augment(Xtr[idx].to(dev)); yb = ytr[idx].to(dev)
            opt.zero_grad(); loss = lossf(model(xb), yb); loss.backward(); opt.step()
        sched.step()
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"  epoch {ep+1}/{epochs} loss {loss.item():.3f}")
    model.eval(); preds = []
    with torch.no_grad():
        Xte = torch.from_numpy(X[te]).float()
        for i in range(0, len(Xte), 64):  # reduced from 128 for larger crops
            preds.append(model(Xte[i:i + 64].to(dev)).argmax(1).cpu().numpy())
    return np.concatenate(preds), model


def report(y_true_idx, y_pred_idx, labels, te, name):
    from sklearn.metrics import accuracy_score, f1_score, classification_report
    acc = accuracy_score(y_true_idx[te], y_pred_idx)
    f1 = f1_score(y_true_idx[te], y_pred_idx, average="macro")
    rep = classification_report(y_true_idx[te], y_pred_idx,
                                labels=range(len(labels)), target_names=labels,
                                zero_division=0)
    return acc, f1, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--focal", action="store_true", help="Use focal loss for hard classes")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if not torch.cuda.is_available():
        print("WARNING: no CUDA GPU detected. mamba-ssm needs a CUDA GPU.\n"
              "Run this on the GPU machine (see README_MAMBA.md).")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)

    d = np.load("cell_crops_masked.npz", allow_pickle=True)
    X = d["X"].astype(np.float32); conds = d["conds"].astype(str)
    fields = d["fields"].astype(str)
    print(f"loaded {len(X)} crops, shape {X.shape}")

    tr, te = split_by_field(fields, conds)
    print(f"train {tr.sum()} / test {te.sum()} cells (field-grouped)")

    # 5-class
    y5 = np.array([CONDS.index(c) for c in conds])
    p5, net5 = train_eval(X, y5, tr, te, 5, args.epochs, args.depth, dev, args.focal)
    acc5, f5, rep5 = report(y5, p5, CONDS, te, "5-class")
    torch.save({"state_dict": net5.state_dict(), "depth": args.depth},
               os.path.join(OUT, "mamba_model.pt"))           # record (GPU-only to reuse)

    # 3-class
    grp = np.array([GROUPS.index(COND2GROUP[c]) for c in conds])
    p3, _ = train_eval(X, grp, tr, te, 3, args.epochs, args.depth, dev, args.focal)
    acc3, f3, rep3 = report(grp, p3, GROUPS, te, "3-class")

    text = (f"Vision-Mamba on nucleus-anchored cell crops (field-grouped hold-out)\n"
            f"device: {dev} | crops: {len(X)} | depth: {args.depth} | epochs: {args.epochs}\n"
            f"train/test cells: {int(tr.sum())}/{int(te.sum())}\n\n"
            f"=== 5-class (DMSO/IL13/TNFa/H2o2/bgal) ===\n"
            f"accuracy {acc5:.3f}  macro-F1 {f5:.3f}\n{rep5}\n\n"
            f"=== 3-class (control/inflammation/senescence) ===\n"
            f"accuracy {acc3:.3f}  macro-F1 {f3:.3f}\n{rep3}\n\n"
            f"Reference (hand-crafted features, field-grouped): RF 5-class 0.54, "
            f"3-class 0.62 | CNN 0.66 | ResNet-TL 0.66.\n"
            f"CAVEAT: n=1 (one well per condition) -> within-experiment "
            f"separability, NOT biological generalisation.\n")
    open(os.path.join(OUT, "mamba_report.txt"), "w", encoding="utf-8").write(text)
    print("\n" + text)

    # confusion (5-class)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y5[te], p5, labels=range(5), normalize="true")
        plt.figure(figsize=(5.5, 5)); plt.imshow(cm, cmap="Greens", vmin=0, vmax=1)
        plt.xticks(range(5), CONDS, rotation=45); plt.yticks(range(5), CONDS)
        for i in range(5):
            for j in range(5):
                plt.text(j, i, f"{cm[i,j]:.2f}", ha="center", va="center",
                         color="white" if cm[i, j] > .5 else "black")
        plt.title(f"Vision-Mamba 5-class (field-grouped) acc={acc5:.2f}")
        plt.ylabel("true"); plt.xlabel("pred"); plt.colorbar(fraction=0.046)
        plt.tight_layout(); plt.savefig(os.path.join(OUT, "mamba_confusion.png"), dpi=600)
    except Exception as e:
        print("plot skipped:", e)

    np.savez(os.path.join(OUT, "mamba_predictions.npz"),
             pred5=p5, true5=y5[te], pred3=p3, true3=grp[te],
             fields_test=fields[te])
    print(f"\nOutputs in ./{OUT}/  — send mamba_report.txt + mamba_confusion.png back.")


if __name__ == "__main__":
    main()
