"""
ResNet18 transfer learning — GPU (also runs fine on CPU; already done there
for the full 5-fold CV in changed_architecture/models_vit_mamba.py). Included
here so a GPU platform can reproduce it quickly (~seconds/fold) and confirm
consistency with the CPU numbers before trusting the ViT/Mamba GPU runs.

    python -m src.train_resnet18 --all-folds
"""
import argparse
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm

from . import config as C
from .common import (load_manifest, load_crops, class_weights, report,
                     save_confusion, augment, to_input_size)

OUT = C.OUT_DIR / f"resnet18_{C.RUN_TAG}"
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _prep(x, dev):
    x = to_input_size(x, C.RESNET_INPUT)
    return (x - IMNET_MEAN.to(dev)) / IMNET_STD.to(dev)


def train_eval(X, y, tr, te, n_classes, epochs, dev, bs=32):
    net = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Linear(512, n_classes)
    net = net.to(dev)
    w = torch.tensor(class_weights(y[tr], n_classes)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = nn.CrossEntropyLoss(weight=w)
    Xtr = torch.from_numpy(X[tr]); ytr = torch.from_numpy(y[tr]).long()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            xb = _prep(augment(Xtr[idx]).to(dev), dev)
            opt.zero_grad()
            loss = lossf(net(xb), ytr[idx].to(dev))
            loss.backward()
            opt.step()
        sched.step()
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
    ap.add_argument("--all-folds", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)

    df = load_manifest()
    X = load_crops(df)
    y5 = df["y"].values
    folds = list(range(C.N_FOLDS)) if args.all_folds else [C.HOLDOUT_FOLD]

    pred5 = np.full(len(df), -1)
    for k in folds:
        tr = np.where(df["fold"].values != k)[0]
        te = np.where(df["fold"].values == k)[0]
        p5, net = train_eval(X, y5, tr, te, 5, args.epochs, dev)
        pred5[te] = p5
        if k == C.HOLDOUT_FOLD:
            torch.save(net.state_dict(), OUT / "resnet18_model_holdout.pt")

    ho = df["fold"].values == C.HOLDOUT_FOLD
    scored = pred5 >= 0
    acc_ho, f1_ho, rep_ho = report(y5[ho], pred5[ho], C.CONDITIONS)
    text = [f"ResNet18 transfer learning on crop protocol {C.CROP_PROTOCOL} "
            f"({C.CROP_SIZE}px native -> {C.RESNET_INPUT}px) [mito,nuc,dic]\n"
            f"device: {dev} | epochs: {args.epochs} | folds trained: {folds}\n\n"
            f"=== HOLD-OUT FOLD {C.HOLDOUT_FOLD} ===\n"
            f"accuracy {acc_ho:.3f}  macro-F1 {f1_ho:.3f}\n{rep_ho}\n"]
    if args.all_folds:
        acc_oof, f1_oof, _ = report(y5[scored], pred5[scored], C.CONDITIONS)
        text.append(f"=== OUT-OF-FOLD (all {C.N_FOLDS} folds) ===\n"
                    f"OOF accuracy {acc_oof:.3f}  macro-F1 {f1_oof:.3f}\n"
                    f"(compare to CPU run: OOF 0.610 / holdout 0.638, bgal F1 0.907)\n")
    (OUT / "resnet18_report.txt").write_text("".join(text), encoding="utf-8")
    print("\n" + "".join(text))
    save_confusion(y5[ho], pred5[ho], C.CONDITIONS,
                   f"ResNet18 holdout fold {C.HOLDOUT_FOLD} acc={acc_ho:.2f}",
                   OUT / "resnet18_confusion.png")
    # predictions saved so analyze_stability.py can run McNemar vs ViT
    np.savez(OUT / "resnet18_predictions.npz", pred5=pred5, true5=y5,
             fold=df["fold"].values, field=df["field"].values)
    print(f"\nOutputs in {OUT}/")


if __name__ == "__main__":
    main()
