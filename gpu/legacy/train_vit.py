"""
ViT classifier on the SAME nucleus-anchored single-cell crops — run on GPU.

Pretrained ViT-B/16 (ImageNet), fine-tuned on the crops
(channels = mito + nucleus + overlay). Same field-grouped split and
reporting as train_mamba.py, so the two are directly comparable.

    python train_vit.py                  # transfer learning (recommended)
    python train_vit.py --epochs 25 --freeze   # frozen backbone + linear head
    python train_vit.py --focal                 # use focal loss for hard classes

Outputs (./vit_out/):
    vit_report.txt, vit_confusion.png, vit_predictions.npz
"""
import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm

from train_mamba import (CONDS, COND2GROUP, GROUPS, split_by_field, augment,
                          report, FocalLoss)

OUT = "vit_out_masked"
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _prep(x, dev):
    # x: (B,3,224,224) 0..1 -> ImageNet-normalise (crops are now natively 224)
    return (x - IMNET_MEAN.to(dev)) / IMNET_STD.to(dev)


def build(n_classes, freeze):
    net = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1)
    if freeze:
        for p in net.parameters():
            p.requires_grad = False
    net.heads = nn.Sequential(nn.Linear(768, n_classes))
    return net


def train_eval(X, y_idx, tr, te, n_classes, epochs, freeze, dev, use_focal=False):
    net = build(n_classes, freeze).to(dev)
    cnt = np.bincount(y_idx[tr], minlength=n_classes)
    w = torch.tensor((cnt.sum() / (cnt + 1)).astype(np.float32)).to(dev)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=(1e-3 if freeze else 3e-5), weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = FocalLoss(alpha=w, gamma=2.0) if use_focal else nn.CrossEntropyLoss(weight=w)
    Xtr = torch.from_numpy(X[tr]).float(); ytr = torch.from_numpy(y_idx[tr]).long()
    bs = 32
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            xb = _prep(augment(Xtr[idx].to(dev)), dev); yb = ytr[idx].to(dev)
            opt.zero_grad(); loss = lossf(net(xb), yb); loss.backward(); opt.step()
        sched.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  epoch {ep+1}/{epochs} loss {loss.item():.3f}")
    net.eval(); preds = []
    with torch.no_grad():
        Xte = torch.from_numpy(X[te]).float()
        for i in range(0, len(Xte), 64):
            preds.append(net(_prep(Xte[i:i + 64].to(dev), dev)).argmax(1).cpu().numpy())
    return np.concatenate(preds), net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--focal", action="store_true", help="Use focal loss for hard classes")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, "| mode:", "frozen+linear" if args.freeze else "fine-tune")

    d = np.load("cell_crops_masked.npz", allow_pickle=True)
    X = d["X"].astype(np.float32); conds = d["conds"].astype(str); fields = d["fields"].astype(str)
    tr, te = split_by_field(fields, conds)
    print(f"train {tr.sum()} / test {te.sum()} (field-grouped)")

    y5 = np.array([CONDS.index(c) for c in conds])
    p5, net5 = train_eval(X, y5, tr, te, 5, args.epochs, args.freeze, dev, args.focal)
    acc5, f5, rep5 = report(y5, p5, CONDS, te, "5-class")
    # save the 5-class ViT weights so it can be added to the web app (CPU-runnable)
    torch.save(net5.state_dict(), os.path.join(OUT, "vit_model.pt"))
    print("saved vit_model.pt (5-class) for the web app")

    grp = np.array([GROUPS.index(COND2GROUP[c]) for c in conds])
    p3, _ = train_eval(X, grp, tr, te, 3, args.epochs, args.freeze, dev, args.focal)
    acc3, f3, rep3 = report(grp, p3, GROUPS, te, "3-class")

    text = (f"ViT-B/16 ({'frozen+linear' if args.freeze else 'transfer-learning fine-tune'}) "
            f"on nucleus-anchored cell crops (field-grouped hold-out)\n"
            f"device: {dev} | crops: {len(X)} | epochs: {args.epochs}\n"
            f"train/test cells: {int(tr.sum())}/{int(te.sum())}\n\n"
            f"=== 5-class ===\naccuracy {acc5:.3f}  macro-F1 {f5:.3f}\n{rep5}\n\n"
            f"=== 3-class (control/inflammation/senescence) ===\n"
            f"accuracy {acc3:.3f}  macro-F1 {f3:.3f}\n{rep3}\n\n"
            f"Reference (field-grouped): RF 5-class 0.54 / 3-class 0.62 | "
            f"CNN 0.66 | ResNet-TL 0.66.\n"
            f"CAVEAT: n=1 (one well/condition) -> within-experiment separability, "
            f"not biological generalisation.\n")
    open(os.path.join(OUT, "vit_report.txt"), "w", encoding="utf-8").write(text)
    print("\n" + text)

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y5[te], p5, labels=range(5), normalize="true")
        plt.figure(figsize=(5.5, 5)); plt.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        plt.xticks(range(5), CONDS, rotation=45); plt.yticks(range(5), CONDS)
        for i in range(5):
            for j in range(5):
                plt.text(j, i, f"{cm[i,j]:.2f}", ha="center", va="center",
                         color="white" if cm[i, j] > .5 else "black")
        plt.title(f"ViT 5-class (field-grouped) acc={acc5:.2f}")
        plt.ylabel("true"); plt.xlabel("pred"); plt.colorbar(fraction=0.046)
        plt.tight_layout(); plt.savefig(os.path.join(OUT, "vit_confusion.png"), dpi=600)
    except Exception as e:
        print("plot skipped:", e)

    np.savez(os.path.join(OUT, "vit_predictions.npz"),
             pred5=p5, true5=y5[te], pred3=p3, true3=grp[te], fields_test=fields[te])
    print(f"\nOutputs in ./{OUT}/ — send vit_report.txt + vit_confusion.png back.")


if __name__ == "__main__":
    main()
