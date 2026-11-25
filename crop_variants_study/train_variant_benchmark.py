"""
Cropping-strategy benchmark: same cells, same canonical 5 folds, same small
CNN, same input size and training budget -- ONLY the crop policy varies.

Variants:
  v1_legacy  128 px window -> 64 px stored, unmasked (the original protocol)
  unmasked   256 px window, native, no mask       (DeepProfiler-style context)
  softmask   256 px window, background x0.25      (attenuated context)
  hardmask   256 px window, background zeroed     (= protocol v2)
  mask4ch    hardmask + binary mask as 4th input channel

All crops are resized to a common network input (default 96 px) so the
network capacity and optimisation are identical; what differs is window
size, masking policy and stored resolution -- i.e. the protocol itself.

CPU-friendly by design (small CNN); the winning variant should then be
confirmed with ViT on the GPU machine. Results are appended to
results.csv after each variant so partial runs are never lost.

Run:  python crop_variants_study/train_variant_benchmark.py
      python crop_variants_study/train_variant_benchmark.py --variants hardmask mask4ch
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent
SEED = 980
CONDITIONS = ["DMSO", "IL13", "TNFa", "H2o2", "bgal"]

VARIANTS = {
    "v1_legacy": (DATA / "canonical_manifest.csv", DATA / "crops", 3),
    "unmasked": (DATA / "crop_variants/manifest_unmasked.csv",
                 DATA / "crop_variants/unmasked", 3),
    "softmask": (DATA / "crop_variants/manifest_softmask.csv",
                 DATA / "crop_variants/softmask", 3),
    "hardmask": (DATA / "canonical_manifest_v2.csv", DATA / "crops_v2", 3),
    "mask4ch": (DATA / "crop_variants/manifest_mask4ch.csv",
                DATA / "crop_variants/mask4ch", 4),
}


class SmallCNN(nn.Module):
    """Same architecture as the channel-ablation CNN (fully conv + GAP)."""

    def __init__(self, in_ch, n_classes=5):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1),
                                 nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(in_ch, 16), blk(16, 32), blk(32, 64))
        self.h = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                               nn.Linear(64, n_classes))

    def forward(self, x):
        return self.h(self.f(x))


def load_variant(name, size, qc_file=None):
    manifest, crop_dir, n_ch = VARIANTS[name]
    df = pd.read_csv(manifest)
    if qc_file:
        qc = pd.read_csv(qc_file)
        keep = qc[qc["qc_single"]][["condition", "field", "cell_id"]]
        df = df.merge(keep, on=["condition", "field", "cell_id"], how="inner")
        print(f"    QC filter: {len(df)} cells kept")
    df["y"] = df["condition"].map({c: i for i, c in enumerate(CONDITIONS)})
    X = np.zeros((len(df), n_ch, size, size), np.float32)
    for i, rel in enumerate(df["crop_path"].values):
        im = Image.open(crop_dir / rel)
        if im.size != (size, size):
            im = im.resize((size, size), Image.BILINEAR)
        a = np.asarray(im, dtype=np.float32) / 255.0
        X[i] = a.transpose(2, 0, 1)[:n_ch]
    return df, X, n_ch


def augment(x):
    if np.random.rand() < 0.5:
        x = torch.flip(x, [3])
    if np.random.rand() < 0.5:
        x = torch.flip(x, [2])
    return torch.rot90(x, int(np.random.randint(4)), [2, 3])


def run_variant(name, size, epochs, bs=64, qc_file=None):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    df, X, n_ch = load_variant(name, size, qc_file)
    y = df["y"].values
    folds = df["fold"].values
    oof = np.full(len(y), -1)
    t0 = time.time()
    for k in sorted(set(folds)):
        tr = np.where(folds != k)[0]
        te = np.where(folds == k)[0]
        net = SmallCNN(n_ch)
        cnt = np.bincount(y[tr], minlength=5)
        w = torch.tensor((cnt.sum() / np.maximum(cnt, 1)).astype(np.float32))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        lossf = nn.CrossEntropyLoss(weight=w)
        Xtr = torch.from_numpy(X[tr])
        ytr = torch.from_numpy(y[tr]).long()
        for ep in range(epochs):
            net.train()
            perm = torch.randperm(len(Xtr))
            for i in range(0, len(Xtr), bs):
                idx = perm[i:i + bs]
                opt.zero_grad()
                loss = lossf(net(augment(Xtr[idx])), ytr[idx])
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            Xte = torch.from_numpy(X[te])
            preds = [net(Xte[i:i + 128]).argmax(1).numpy()
                     for i in range(0, len(Xte), 128)]
        oof[te] = np.concatenate(preds)
        print(f"    fold {k} done ({time.time() - t0:.0f}s)", flush=True)

    row = {"variant": name + ("_qc" if qc_file else ""), "n": len(y),
           "input_px": size, "epochs": epochs,
           "oof_acc": round(accuracy_score(y, oof), 4),
           "macro_f1": round(f1_score(y, oof, average="macro"), 4)}
    for ci, cond in enumerate(CONDITIONS):
        row[f"{cond}_f1"] = round(f1_score(y == ci, oof == ci), 4)
    row["seconds"] = round(time.time() - t0)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--input", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--qc", default=None,
                    help="canonical_qc.csv: keep only qc_single cells")
    ap.add_argument("--out", default="results.csv")
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    res_path = OUT / args.out
    rows = []
    for name in args.variants:
        if not VARIANTS[name][0].exists():
            print(f"{name}: manifest missing, skipped")
            continue
        print(f"== {name} ==", flush=True)
        rows.append(run_variant(name, args.input, args.epochs, qc_file=args.qc))
        pd.DataFrame(rows).to_csv(res_path, index=False)  # incremental save
    print("\n" + pd.DataFrame(rows).to_string(index=False))
    print(f"\nresults -> {res_path}")


if __name__ == "__main__":
    main()
