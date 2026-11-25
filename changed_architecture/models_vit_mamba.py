"""
Stage 5c — ViT / Vision-Mamba / ResNet18 on single-cell crops.

Completes the like-for-like leaderboard (review A2): these consume the SAME
canonical field-grouped split as the RF and CNN models, so every row of the
leaderboard is evaluated on identical held-out fields.

    python -m changed_architecture.models_vit_mamba --model vit_probe
    python -m changed_architecture.models_vit_mamba --model resnet18
    python -m changed_architecture.models_vit_mamba --model vit_finetune
    python -m changed_architecture.models_vit_mamba --model mamba
    python -m changed_architecture.models_vit_mamba --model all

CPU BUDGET (measured on this machine, 4 threads — no CUDA):
    vit_probe     frozen ViT-B/16 embeddings extracted ONCE (~7 min for 1054
                  crops), then logistic-regression head under full 5-fold
                  grouped CV -> OOF *and* holdout metrics. Cheap and complete.
    resnet18      ImageNet ResNet18 fine-tuned, ~2 min/fold -> full 5-fold CV.
    vit_finetune  last-2 encoder blocks + head unfrozen, ~60 min, HOLDOUT FOLD
                  ONLY. Full 12-block fine-tuning measured 3.3 h/fold and is
                  not attempted here.
    mamba         VisionMambaCPU (pure-PyTorch selective scan from
                  changed_architecture/cpu_mamba.py) trained from scratch, ~90 min, HOLDOUT
                  FOLD ONLY. The scan is a python loop over patch tokens, so
                  cost scales with token count, not parameters.

HONEST DIFFERENCES vs the original GPU runs (state these in the manuscript):
  * crops here are 64x64 cell-centroid [mito, nucleus, DIC]; the GPU ViT/Mamba
    used 112x112 nucleus-anchored [mito, nucleus, overlay]. Lower resolution
    and a different third channel.
  * vit_probe is a FROZEN-feature linear probe, not the fully fine-tuned ViT
    that scored 0.71 on GPU. vit_finetune is a partial fine-tune. Neither is
    identical to the GPU model; do not present them as reproductions of it.
  * mamba trains fewer epochs at fewer tokens than the GPU run.
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torchvision.models as tvm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report)

from . import config as C
from . import governance as G

warnings.filterwarnings("ignore")

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ----------------------------------------------------------------------
def _resolve_crop_dir():
    for d in (C.CROP_DIR, C.DATA_DIR / "crops"):
        if d.exists():
            return d
    raise FileNotFoundError(
        f"Single-cell crops not found under {C.CROP_DIR} or {C.DATA_DIR / 'crops'}. "
        "Crop PNGs are excluded from the public repository and require raw confocal TIFFs "
        "plus `python -m changed_architecture.extraction`."
    )


def load_crops(df):
    """(N,3,64,64) float32 in 0..1, in the row order of df."""
    crop_dir = _resolve_crop_dir()
    X = np.zeros((len(df), 3, C.CROP_OUT, C.CROP_OUT), np.float32)
    for i, rel in enumerate(df["crop_path"].values):
        X[i] = (np.asarray(Image.open(crop_dir / rel), dtype=np.float32)
                .transpose(2, 0, 1) / 255.0)
    return X


def crop_frame():
    """Canonical dataset restricted to cells that have a crop on disk."""
    df = G.load_dataset()
    df = df[(df["crop_path"].astype(str) != "") & df["crop_path"].notna()]
    df = df.reset_index(drop=True)
    df["y"] = df["condition"].map({c: i for i, c in enumerate(C.CONDITIONS)})
    return df


def _augment(xb):
    """Flips + 90-degree rotations (cells have no canonical orientation)."""
    if torch.rand(1).item() < 0.5:
        xb = torch.flip(xb, dims=[3])
    if torch.rand(1).item() < 0.5:
        xb = torch.flip(xb, dims=[2])
    k = int(torch.randint(0, 4, (1,)).item())
    return torch.rot90(xb, k, dims=[2, 3]) if k else xb


def _imnet(xb, size):
    xb = nn.functional.interpolate(xb, size=size, mode="bilinear",
                                   align_corners=False)
    return (xb - IMNET_MEAN) / IMNET_STD


def _metrics(tag, y_true, y_pred, n_feat=None, oof=None):
    bg = C.CONDITIONS.index("bgal")
    res = dict(model=tag, n=len(y_true),
               holdout_accuracy=round(accuracy_score(y_true, y_pred), 3),
               holdout_macro_f1=round(f1_score(y_true, y_pred, average="macro"), 3),
               holdout_bgal_f1=round(f1_score(y_true == bg, y_pred == bg), 3))
    if n_feat is not None:
        res["n_features"] = n_feat
    if oof is not None:
        yo, po = oof
        res["oof_accuracy"] = round(accuracy_score(yo, po), 3)
        res["oof_macro_f1"] = round(f1_score(yo, po, average="macro"), 3)
    return res


def _confusion(tag, y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred, labels=range(5))
    fig, ax = plt.subplots(figsize=(5, 4.4))
    im = ax.imshow(cm, cmap="Oranges")
    ax.set_xticks(range(5), C.CONDITIONS, rotation=45)
    ax.set_yticks(range(5), C.CONDITIONS)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, shrink=0.8)
    fig.tight_layout()
    fig.savefig(C.DEEP_DIR / f"{tag}_confusion.png", dpi=150)
    plt.close(fig)


def _save(res, tag, y_true, y_pred):
    pd.DataFrame([res]).to_csv(C.DEEP_DIR / f"{tag}_report.csv", index=False)
    pd.DataFrame(classification_report(
        y_true, y_pred, labels=range(5), target_names=C.CONDITIONS,
        output_dict=True, zero_division=0)).T.to_csv(
        C.DEEP_DIR / f"{tag}_classreport.csv")
    print(f"[{tag}] {res}")


# ----------------------------------------------------------------------
def vit_embeddings(df, cache=True):
    """Frozen ImageNet ViT-B/16 CLS embeddings (N, 768). Cached to disk."""
    path = C.DEEP_DIR / "vit_embeddings.npz"
    if cache and path.exists():
        z = np.load(path, allow_pickle=True)
        if len(z["emb"]) == len(df) and list(z["key"]) == list(df["crop_path"]):
            print(f"[vit_probe] reusing cached embeddings {z['emb'].shape}")
            return z["emb"]
    net = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1)
    net.heads = nn.Identity()          # -> 768-d CLS token
    net.eval()
    X = load_crops(df)
    out, bs, t0 = [], 16, time.time()
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs])
            out.append(net(_imnet(xb, 224)).numpy())
            if i % (bs * 10) == 0:
                done = i + bs
                el = time.time() - t0
                print(f"  embed {min(done,len(X))}/{len(X)}  "
                      f"{el:.0f}s elapsed, ~{el/max(done,1)*(len(X)-done):.0f}s left")
    emb = np.concatenate(out)
    np.savez_compressed(path, emb=emb, key=np.array(df["crop_path"]))
    print(f"[vit_probe] embeddings {emb.shape} in {time.time()-t0:.0f}s")
    return emb


def run_vit_probe():
    df = crop_frame()
    emb = vit_embeddings(df)
    y = df["y"].values
    clf = lambda: Pipeline([("sc", StandardScaler()),
                            ("lr", LogisticRegression(max_iter=3000,
                                                      class_weight="balanced",
                                                      C=0.01,
                                                      random_state=C.SEED))])
    oof = np.full(len(df), -1)
    for k, tr, te in G.fold_iter(df):
        m = clf()
        m.fit(emb[tr], y[tr])
        oof[te] = m.predict(emb[te])
    ho = df["fold"].values == C.HOLDOUT_FOLD
    res = _metrics("vit_b16_linear_probe", y[ho], oof[ho], n_feat=768,
                   oof=(y, oof))
    _confusion("vit_b16_linear_probe", y[ho], oof[ho],
               "ViT-B/16 frozen linear probe (holdout fold)")
    _save(res, "vit_b16_linear_probe", y[ho], oof[ho])
    return res


# ----------------------------------------------------------------------
def _train_torch(net, df, X, epochs, bs, lr, size, tag, title, folds=None,
                 imnet=True, weight_decay=0.0):
    """Shared CPU training loop over canonical folds."""
    y = df["y"].values
    folds = folds if folds is not None else [C.HOLDOUT_FOLD]
    preds = np.full(len(df), -1)
    for k in folds:
        tr = np.where(df["fold"].values != k)[0]
        te = np.where(df["fold"].values == k)[0]
        model = net()
        cnt = np.bincount(y[tr], minlength=5)
        w = torch.tensor((cnt.sum() / np.maximum(cnt, 1)).astype(np.float32))
        w = w / w.mean()
        lossf = nn.CrossEntropyLoss(weight=w)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        Xtr = torch.from_numpy(X[tr])
        ytr = torch.from_numpy(y[tr]).long()
        t0 = time.time()
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(Xtr))
            tot = 0.0
            for i in range(0, len(Xtr), bs):
                idx = perm[i:i + bs]
                xb = _augment(Xtr[idx])
                if imnet:
                    xb = _imnet(xb, size)
                opt.zero_grad()
                loss = lossf(model(xb), ytr[idx])
                loss.backward()
                opt.step()
                tot += float(loss) * len(idx)
            sched.step()
            print(f"  [{tag}] fold {k} epoch {ep+1}/{epochs} "
                  f"loss {tot/len(Xtr):.4f}  ({time.time()-t0:.0f}s)")
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(te), 32):
                xb = torch.from_numpy(X[te[i:i + 32]])
                if imnet:
                    xb = _imnet(xb, size)
                out.append(model(xb).argmax(1).numpy())
        preds[te] = np.concatenate(out)
        torch.save(model.state_dict(), C.DEEP_DIR / f"{tag}_fold{k}.pt")

    ho = df["fold"].values == C.HOLDOUT_FOLD
    scored = preds >= 0
    oof = (y[scored], preds[scored]) if len(folds) > 1 else None
    res = _metrics(tag, y[ho], preds[ho], oof=oof)
    _confusion(tag, y[ho], preds[ho], title)
    _save(res, tag, y[ho], preds[ho])
    return res


def run_resnet18(all_folds=True):
    df = crop_frame()
    X = load_crops(df)

    def build():
        net = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
        net.fc = nn.Linear(512, 5)
        return net

    folds = list(range(C.N_FOLDS)) if all_folds else [C.HOLDOUT_FOLD]
    return _train_torch(build, df, X, epochs=15, bs=32, lr=3e-4, size=64,
                        tag="resnet18_transfer",
                        title="ResNet18 ImageNet transfer (holdout fold)",
                        folds=folds, weight_decay=1e-4)


def run_vit_finetune():
    df = crop_frame()
    X = load_crops(df)

    def build():
        net = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1)
        for p in net.parameters():
            p.requires_grad = False
        for blk in list(net.encoder.layers)[-2:]:     # last 2 of 12 blocks
            for p in blk.parameters():
                p.requires_grad = True
        for p in net.encoder.ln.parameters():
            p.requires_grad = True
        net.heads = nn.Sequential(nn.Linear(768, 5))
        return net

    return _train_torch(build, df, X, epochs=8, bs=16, lr=3e-5, size=224,
                        tag="vit_b16_partial_finetune",
                        title="ViT-B/16 partial fine-tune, last 2 blocks (holdout)",
                        folds=[C.HOLDOUT_FOLD], weight_decay=0.05)


def run_mamba():
    from .cpu_mamba import VisionMambaCPU
    df = crop_frame()
    X = load_crops(df)

    def build():
        return VisionMambaCPU(n_classes=5, img=C.CROP_OUT, patch=8,
                              d_model=192, depth=6)

    return _train_torch(build, df, X, epochs=30, bs=64, lr=1e-3, size=None,
                        tag="vision_mamba_scratch",
                        title="Vision-Mamba from scratch, CPU scan (holdout)",
                        folds=[C.HOLDOUT_FOLD], imnet=False, weight_decay=0.01)


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["vit_probe", "resnet18", "vit_finetune", "mamba",
                             "fast", "all"])
    args = ap.parse_args()
    C.ensure_dirs()
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)

    jobs = {"vit_probe": [run_vit_probe], "resnet18": [run_resnet18],
            "vit_finetune": [run_vit_finetune], "mamba": [run_mamba],
            "fast": [run_vit_probe, run_resnet18],
            "all": [run_vit_probe, run_resnet18, run_vit_finetune, run_mamba]}
    for fn in jobs[args.model]:
        t0 = time.time()
        fn()
        print(f"  -> {fn.__name__} finished in {time.time()-t0:.0f}s\n")


if __name__ == "__main__":
    main()
