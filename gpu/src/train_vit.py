"""
ViT-B/16 — FULL fine-tune on single-cell crops, GPU only.

Uses the SAME canonical field-grouped fold assignment as every CPU model
in changed_architecture/ (data/canonical_manifest.csv). Full fine-tuning
was measured at ~1.2 s/image on CPU (3.3h/fold) and was not attempted
there; on GPU this should take a few minutes per fold.

    python -m src.train_vit                        # holdout fold only (fast)
    python -m src.train_vit --all-folds             # full 5-fold OOF (slower)
    python -m src.train_vit --epochs 20 --freeze    # frozen backbone + linear head

Outputs (./outputs/vit/):
    vit_report.txt, vit_confusion.png, vit_predictions.npz, vit_model_fold*.pt
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm

from . import config as C
from .common import (load_manifest, load_crops, class_weights, report,
                     save_confusion, augment, to_input_size)

OUT = C.OUT_DIR / f"vit_{C.RUN_TAG}"
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _prep(x, dev):
    x = to_input_size(x, C.VIT_INPUT)
    return (x - IMNET_MEAN.to(dev)) / IMNET_STD.to(dev)


def build(n_classes, freeze):
    net = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1)
    if freeze:
        for p in net.parameters():
            p.requires_grad = False
    net.heads = nn.Sequential(nn.Linear(768, n_classes))
    return net


def train_eval(X, y, tr, te, n_classes, epochs, freeze, dev, bs=32):
    net = build(n_classes, freeze).to(dev)
    w = torch.tensor(class_weights(y[tr], n_classes)).to(dev)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=(1e-3 if freeze else 3e-5), weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = nn.CrossEntropyLoss(weight=w)
    Xtr = torch.from_numpy(X[tr]); ytr = torch.from_numpy(y[tr]).long()
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            xb = _prep(augment(Xtr[idx]).to(dev), dev)
            yb = ytr[idx].to(dev)
            opt.zero_grad()
            loss = lossf(net(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"    epoch {ep+1}/{epochs} loss {loss.item():.3f} "
                  f"({time.time()-t0:.0f}s)")
    net.eval()
    preds = []
    with torch.no_grad():
        Xte = torch.from_numpy(X[te])
        for i in range(0, len(Xte), bs):
            preds.append(net(_prep(Xte[i:i + bs].to(dev), dev)).argmax(1).cpu().numpy())
    return np.concatenate(preds), net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--all-folds", action="store_true",
                    help="full 5-fold OOF instead of just the holdout fold")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, "| mode:", "frozen+linear" if args.freeze else "full fine-tune")
    if dev == "cpu":
        print("WARNING: no CUDA GPU detected — full fine-tune will be extremely slow.")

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
        p5, net5 = train_eval(X, y5, tr, te, 5, args.epochs, args.freeze, dev)
        pred5[te] = p5
        if k == C.HOLDOUT_FOLD:
            torch.save(net5.state_dict(), OUT / "vit_model_holdout.pt")
        p3, _ = train_eval(X, grp, tr, te, 3, args.epochs, args.freeze, dev)
        pred3[te] = p3

    ho = df["fold"].values == C.HOLDOUT_FOLD
    scored = pred5 >= 0
    acc5_ho, f5_ho, rep5_ho = report(y5[ho], pred5[ho], C.CONDITIONS)
    acc3_ho, f3_ho, rep3_ho = report(grp[ho], pred3[ho], C.GROUPS)
    text = [f"ViT-B/16 ({'frozen+linear' if args.freeze else 'FULL fine-tune'}) "
            f"on crop protocol {C.CROP_PROTOCOL} "
            f"({C.CROP_SIZE}px native -> {C.VIT_INPUT}px) [mito,nuc,dic]\n"
            f"device: {dev} | epochs: {args.epochs} | folds trained: {folds}\n"
            f"canonical split: data/canonical_manifest.csv (same as CPU leaderboard)\n\n"
            f"=== HOLD-OUT FOLD {C.HOLDOUT_FOLD} (comparable to CPU leaderboard row"
            f" 'vit_b16_linear_probe' / 'resnet18_transfer') ===\n"
            f"5-class  accuracy {acc5_ho:.3f}  macro-F1 {f5_ho:.3f}\n{rep5_ho}\n"
            f"3-class  accuracy {acc3_ho:.3f}  macro-F1 {f3_ho:.3f}\n{rep3_ho}\n"]
    if args.all_folds:
        acc5_oof, f5_oof, _ = report(y5[scored], pred5[scored], C.CONDITIONS)
        text.append(f"\n=== OUT-OF-FOLD (all {C.N_FOLDS} folds) ===\n"
                    f"5-class  OOF accuracy {acc5_oof:.3f}  macro-F1 {f5_oof:.3f}\n")
    text.append("\nCAVEAT: n=1 biological replicate (one well per condition) -> "
                "within-experiment separability, NOT biological generalisation.\n")
    (OUT / "vit_report.txt").write_text("".join(text), encoding="utf-8")
    print("\n" + "".join(text))

    save_confusion(y5[ho], pred5[ho], C.CONDITIONS,
                   f"ViT-B/16 5-class holdout fold {C.HOLDOUT_FOLD} acc={acc5_ho:.2f}",
                   OUT / "vit_confusion.png")
    np.savez(OUT / "vit_predictions.npz", pred5=pred5, true5=y5, pred3=pred3,
             true3=grp, fold=df["fold"].values, field=df["field"].values)
    print(f"\nOutputs in {OUT}/  — bring back vit_report.txt + vit_confusion.png "
          "+ vit_predictions.npz.")


if __name__ == "__main__":
    main()
