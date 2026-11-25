"""
Vision-Mamba — GPU only (mamba-ssm uses CUDA kernels).

Same canonical field-grouped folds as every other model in this package and
in changed_architecture/ (data/canonical_manifest.csv), so results join the
CPU leaderboard directly instead of needing separate interpretation.

The CPU side already ran a pure-PyTorch emulation of this model
(models_vit_mamba.py::run_mamba, tag "vision_mamba_scratch") at 64x64/patch8/
depth6/30 epochs — expect this GPU run to match it in architecture but train
faster and can use more epochs/patches if desired.

    python -m src.train_mamba                       # holdout fold, depth 6
    python -m src.train_mamba --all-folds --epochs 60
    python -m src.train_mamba --patch 4 --depth 8    # finer tokens, deeper stack

Outputs (./outputs/mamba/):
    mamba_report.txt, mamba_confusion.png, mamba_predictions.npz, mamba_model_holdout.pt
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn

from . import config as C
from .common import (load_manifest, load_crops, class_weights, report,
                     save_confusion, augment, to_input_size)


class VisionMamba(nn.Module):
    def __init__(self, n_classes, img=C.CROP_SIZE, patch=8, d_model=192, depth=6):
        super().__init__()
        from mamba_ssm import Mamba          # CUDA kernels — GPU only
        self.patch = nn.Conv2d(3, d_model, patch, patch)
        n_tok = (img // patch) ** 2
        self.pos = nn.Parameter(torch.zeros(1, n_tok, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(
            [Mamba(d_model=d_model, d_state=16, d_conv=4, expand=2) for _ in range(depth)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(0.2),
                                  nn.Linear(d_model, n_classes))

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)      # B, L, D
        x = x + self.pos
        for blk, nm in zip(self.blocks, self.norms):
            x = x + blk(nm(x))                             # residual Mamba block
        return self.head(x.mean(1))


def train_eval(X, y, tr, te, n_classes, epochs, patch, depth, dev, bs=64):
    # img=MAMBA_INPUT: under protocol v2 crops are 256 native, downsampled to
    # 128 here (patch 8 -> 256 tokens vs v1's 64; d_model/depth unchanged so
    # the only altered factor is the crop protocol).
    model = VisionMamba(n_classes, img=C.MAMBA_INPUT, patch=patch, depth=depth).to(dev)
    w = torch.tensor(class_weights(y[tr], n_classes)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = nn.CrossEntropyLoss(weight=w)
    Xtr = torch.from_numpy(X[tr]); ytr = torch.from_numpy(y[tr]).long()
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            xb = to_input_size(augment(Xtr[idx]).to(dev), C.MAMBA_INPUT)
            yb = ytr[idx].to(dev)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"    epoch {ep+1}/{epochs} loss {loss.item():.3f} "
                  f"({time.time()-t0:.0f}s)")
    model.eval()
    preds = []
    with torch.no_grad():
        Xte = torch.from_numpy(X[te])
        for i in range(0, len(Xte), 128):
            xb = to_input_size(Xte[i:i + 128].to(dev), C.MAMBA_INPUT)
            preds.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(preds), model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--patch", type=int, default=8)
    ap.add_argument("--all-folds", action="store_true")
    args = ap.parse_args()
    OUT = C.OUT_DIR / f"mamba_{C.RUN_TAG}"
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU detected. mamba-ssm requires CUDA — "
                         "run this script on the GPU machine.")
    dev = "cuda"
    print("device:", dev, "| patch:", args.patch, "| depth:", args.depth)

    df = load_manifest()
    X = load_crops(df)
    y5, grp = df["y"].values, df["grp"].values
    folds = list(range(C.N_FOLDS)) if args.all_folds else [C.HOLDOUT_FOLD]

    pred5 = np.full(len(df), -1)
    pred3 = np.full(len(df), -1)
    for k in folds:
        tr = np.where(df["fold"].values != k)[0]
        te = np.where(df["fold"].values == k)[0]
        print(f"\n== fold {k}: train {len(tr)} / test {len(te)} (field-grouped) ==")
        p5, net5 = train_eval(X, y5, tr, te, 5, args.epochs, args.patch, args.depth, dev)
        pred5[te] = p5
        if k == C.HOLDOUT_FOLD:
            torch.save({"state_dict": net5.state_dict(), "depth": args.depth,
                       "patch": args.patch}, OUT / "mamba_model_holdout.pt")
        p3, _ = train_eval(X, grp, tr, te, 3, args.epochs, args.patch, args.depth, dev)
        pred3[te] = p3

    ho = df["fold"].values == C.HOLDOUT_FOLD
    scored = pred5 >= 0
    acc5_ho, f5_ho, rep5_ho = report(y5[ho], pred5[ho], C.CONDITIONS)
    acc3_ho, f3_ho, rep3_ho = report(grp[ho], pred3[ho], C.GROUPS)
    text = [f"Vision-Mamba on crop protocol {C.CROP_PROTOCOL} "
            f"({C.CROP_SIZE}px native -> {C.MAMBA_INPUT}px) [mito,nuc,dic] "
            f"(real mamba_ssm CUDA)\n"
            f"device: {dev} | patch: {args.patch} | depth: {args.depth} | "
            f"epochs: {args.epochs} | folds trained: {folds}\n"
            f"canonical split: data/canonical_manifest.csv (same as CPU leaderboard)\n\n"
            f"=== HOLD-OUT FOLD {C.HOLDOUT_FOLD} (comparable to CPU leaderboard row"
            f" 'vision_mamba_scratch' — pure-PyTorch CPU emulation) ===\n"
            f"5-class  accuracy {acc5_ho:.3f}  macro-F1 {f5_ho:.3f}\n{rep5_ho}\n"
            f"3-class  accuracy {acc3_ho:.3f}  macro-F1 {f3_ho:.3f}\n{rep3_ho}\n"]
    if args.all_folds:
        acc5_oof, f5_oof, _ = report(y5[scored], pred5[scored], C.CONDITIONS)
        text.append(f"\n=== OUT-OF-FOLD (all {C.N_FOLDS} folds) ===\n"
                    f"5-class  OOF accuracy {acc5_oof:.3f}  macro-F1 {f5_oof:.3f}\n")
    text.append("\nCAVEAT: n=1 biological replicate (one well per condition) -> "
                "within-experiment separability, NOT biological generalisation.\n")
    (OUT / "mamba_report.txt").write_text("".join(text), encoding="utf-8")
    print("\n" + "".join(text))

    save_confusion(y5[ho], pred5[ho], C.CONDITIONS,
                   f"Vision-Mamba 5-class holdout fold {C.HOLDOUT_FOLD} acc={acc5_ho:.2f}",
                   OUT / "mamba_confusion.png")
    np.savez(OUT / "mamba_predictions.npz", pred5=pred5, true5=y5, pred3=pred3,
             true3=grp, fold=df["fold"].values, field=df["field"].values)
    print(f"\nOutputs in {OUT}/  — bring back mamba_report.txt + mamba_confusion.png "
          "+ mamba_predictions.npz.")


if __name__ == "__main__":
    main()
