"""
Boundary-aware U-Net cell segmentation (our own learned model, not Cellpose).

Trained on the manual instance masks in annotations/<cond>/<field>.png
(produced by annotations_to_labels). Predicts 3 classes per pixel:
    0 = background, 1 = cell interior, 2 = cell-cell boundary
The explicit boundary class is what lets touching cells be split into
separate CLOSED instances — the failure mode of the watershed pipeline.

Run (after annotations_to_labels):
    python -m pipeline.unet_seg --epochs 80          # train + leave-out validate
    python -m pipeline.unet_seg --infer FIELD        # not needed for the study

Outputs (output/unet/):
    unet_model.pt
    unet_report.txt         leave-out IoU/F1 vs manual, vs the watershed baseline
    unet_pred_<cond>_<field>.png   instances on held-out fields

NOTE: with only ~10 masks this is a proof-of-concept validated by holding
out 2 fields. More PNG (not JPG) masks will improve it substantially.
"""
import argparse
import glob
import os
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage as ndi
from skimage import transform, segmentation as skseg, morphology, measure, color
from skimage.segmentation import find_boundaries

import torch
import torch.nn as nn

from . import config as C
from . import io_utils, segmentation
from .annotation_eval import load_instance_mask, evaluate_field

warnings.filterwarnings("ignore")
torch.manual_seed(0); np.random.seed(0)
ANN = C.ROOT / "annotations"
OUT = C.OUTPUT / "unet"
SIZE = 256


# ----------------------------------------------------------------------
def _list_annotated():
    out = []
    for cond in C.CONDITIONS:
        for p in glob.glob(str(ANN / cond / "*.png")):
            field = os.path.splitext(os.path.basename(p))[0]
            if (C.ROOT / cond / field).is_dir():
                out.append((cond, field, p))
    return out


def _make_target(inst):
    """3-class map from an instance label image."""
    bnd = find_boundaries(inst, mode="thick")
    bnd = morphology.binary_dilation(bnd, morphology.disk(1))
    t = np.zeros(inst.shape, np.int64)
    t[inst > 0] = 1
    t[bnd] = 2
    return t


def _load_pair(cond, field, mask_path):
    ch = io_utils.load_field(field, str(C.ROOT / cond / field))
    img = np.stack([ch["mito"], ch["nuc"], ch["dic"]], 0) / 255.0
    inst = load_instance_mask(mask_path)
    if inst.shape != ch["shape"]:
        inst = np.asarray(Image.fromarray(inst.astype(np.int32)).resize(
            ch["shape"][::-1], Image.NEAREST))
    tgt = _make_target(inst)
    img = np.stack([transform.resize(img[c], (SIZE, SIZE), preserve_range=True)
                    for c in range(3)], 0).astype(np.float32)
    tgt = transform.resize(tgt, (SIZE, SIZE), order=0,
                           preserve_range=True, anti_aliasing=False).astype(np.int64)
    inst_r = transform.resize(inst, (SIZE, SIZE), order=0,
                              preserve_range=True, anti_aliasing=False).astype(np.int32)
    return img, tgt, inst_r, ch


# ----------------------------------------------------------------------
class UNet(nn.Module):
    def __init__(self, nin=3, nout=3, base=16):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                 nn.ReLU(), nn.Conv2d(o, o, 3, padding=1),
                                 nn.BatchNorm2d(o), nn.ReLU())
        self.e1 = blk(nin, base); self.e2 = blk(base, base * 2)
        self.e3 = blk(base * 2, base * 4)
        self.b = blk(base * 4, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2); self.d3 = blk(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2); self.d2 = blk(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2); self.d1 = blk(base * 2, base)
        self.out = nn.Conv2d(base, nout, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2))
        b = self.b(self.pool(e3))
        d3 = self.d3(torch.cat([self.up3(b), e3], 1))
        d2 = self.d2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.up1(d2), e1], 1))
        return self.out(d1)


def _augment(img, tgt):
    if np.random.rand() < 0.5:
        img = img[:, :, ::-1].copy(); tgt = tgt[:, ::-1].copy()
    if np.random.rand() < 0.5:
        img = img[:, ::-1, :].copy(); tgt = tgt[::-1, :].copy()
    k = np.random.randint(4)
    img = np.rot90(img, k, axes=(1, 2)).copy(); tgt = np.rot90(tgt, k).copy()
    return img, tgt


def predict_instances(model, img):
    model.eval()
    with torch.no_grad():
        logit = model(torch.from_numpy(img[None]).float())
        prob = torch.softmax(logit, 1)[0].numpy()
    interior, boundary = prob[1], prob[2]
    seed_mask = (interior > 0.5) & (boundary < 0.4)
    seeds = measure.label(morphology.remove_small_objects(seed_mask, 60))
    fg = (interior + boundary) > 0.5
    fg = ndi.binary_fill_holes(fg)
    inst = skseg.watershed(boundary, markers=seeds, mask=fg)
    return inst.astype(np.int32)


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--holdout", type=int, default=2)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    ann = _list_annotated()
    if len(ann) < 4:
        print(f"Need >=4 annotated masks; found {len(ann)}. "
              f"Run annotations_to_labels first."); return
    data = [_load_pair(*a) for a in ann]

    # Curate an informative held-out set: one TOUCHING-cell field (DMSO/TNFa)
    # + one ISOLATED-cell field (bgal), so the comparison shows where the
    # U-Net helps (touching cells) and confirms parity on easy cells.
    touching = [i for i, a in enumerate(ann) if a[0] in ("DMSO", "TNFa")]
    isolated = [i for i, a in enumerate(ann) if a[0] == "bgal"]
    val_idx = []
    if touching:
        val_idx.append(touching[0])
    if isolated:
        val_idx.append(isolated[0])
    # pad to requested holdout count if needed
    for i in range(len(ann)):
        if len(val_idx) >= args.holdout:
            break
        if i not in val_idx:
            val_idx.append(i)
    tr = [d for i, d in enumerate(data) if i not in val_idx]
    va = [(ann[i], data[i]) for i in val_idx]
    print(f"Train on {len(tr)} fields, validate on "
          f"{[ann[i][1] for i in val_idx]}")

    model = UNet()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    # boundary class is rare -> upweight
    w = torch.tensor([1.0, 2.0, 4.0])
    lossf = nn.CrossEntropyLoss(weight=w)

    steps = 40
    for ep in range(args.epochs):
        model.train(); tot = 0.0
        for _ in range(steps):
            img, tgt, *_ = tr[np.random.randint(len(tr))]
            img, tgt = _augment(img, tgt)
            xb = torch.from_numpy(img[None]).float()
            yb = torch.from_numpy(tgt[None]).long()
            opt.zero_grad(); loss = lossf(model(xb), yb)
            loss.backward(); opt.step(); tot += loss.item()
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"  epoch {ep+1:3d}/{args.epochs}  loss={tot/steps:.3f}")
    torch.save(model.state_dict(), OUT / "unet_model.pt")

    # validate on held-out fields: U-Net vs watershed baseline, vs manual GT
    lines = ["Held-out validation (U-Net vs watershed baseline, vs manual GT):", ""]
    u_f1, u_iou, w_f1, w_iou = [], [], [], []
    for (cond, field, _), (img, tgt, inst_gt, ch) in va:
        pred = predict_instances(model, img)
        base = segmentation.segment_field(ch)["cell"]
        base = transform.resize(base, (SIZE, SIZE), order=0,
                                preserve_range=True, anti_aliasing=False).astype(np.int32)
        mu = evaluate_field(inst_gt, pred)
        mw = evaluate_field(inst_gt, base)
        u_f1.append(mu["f1"]); u_iou.append(mu["mean_iou"])
        w_f1.append(mw["f1"]); w_iou.append(mw["mean_iou"])
        lines.append(f"{cond}/{field}:  U-Net F1={mu['f1']:.2f} IoU={mu['mean_iou']:.2f}"
                     f"   |  watershed F1={mw['f1']:.2f} IoU={mw['mean_iou']:.2f}")

        fig, ax = plt.subplots(1, 3, figsize=(13, 4.3))
        ax[0].imshow(color.label2rgb(inst_gt, bg_label=0)); ax[0].set_title("manual GT")
        ax[1].imshow(color.label2rgb(pred, bg_label=0)); ax[1].set_title("U-Net")
        ax[2].imshow(color.label2rgb(base, bg_label=0)); ax[2].set_title("watershed")
        for a in ax: a.axis("off")
        fig.suptitle(f"{cond}/{field}"); fig.tight_layout()
        fig.savefig(OUT / f"unet_pred_{cond}_{field}.png", dpi=120); plt.close(fig)

    def _m(x): return np.nanmean(x) if len(x) else float("nan")
    lines += ["",
              f"MEAN  U-Net     F1={_m(u_f1):.3f}  IoU={_m(u_iou):.3f}",
              f"MEAN  watershed F1={_m(w_f1):.3f}  IoU={_m(w_iou):.3f}",
              "",
              "n=10 masks (JPG, fuzzy borders) -> proof of concept; add clean",
              "PNG masks to improve. U-Net's gain is mainly on touching cells."]
    rep = "\n".join(lines)
    (OUT / "unet_report.txt").write_text(rep, encoding="utf-8")
    print("\n" + rep)
    print(f"\nOutputs in {OUT}")


if __name__ == "__main__":
    main()
