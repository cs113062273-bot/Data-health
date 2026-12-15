"""v3 tumour segmentation: patient-level 5-fold CV on the unified dataset.

Each fold model is trained on 4/5 of the patients and predicts every image of the
held-out patients (out-of-fold, OOF). The last epoch is kept; the test fold is
never used for selection. Weights go to models/v3/ (git-ignored).

Example
  python scripts/v3_train.py --name unet_r34 --arch unet --encoder resnet34 --epochs 40
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "output" / "v3_unified"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def augment(size: int) -> A.Compose:
    # No flips: left/right anatomy is fixed (liver on the image left).
    return A.Compose([
        A.Affine(scale=(0.8, 1.25), translate_percent=(-0.08, 0.08), rotate=(-15, 15), shear=(-5, 5),
                 border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0, p=0.9),
        A.RandomBrightnessContrast(0.25, 0.25, p=0.8),
        A.RandomGamma((70, 150), p=0.5),
        A.OneOf([A.GaussianBlur(blur_limit=(3, 5)), A.GaussNoise(std_range=(0.01, 0.05)),
                 A.Sharpen(alpha=(0.1, 0.3))], p=0.4),
        A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(0.03, 0.08),
                        hole_width_range=(0.03, 0.08), fill=0, fill_mask=None, p=0.2),
    ])


def to_tensor(img: np.ndarray) -> torch.Tensor:
    x = (img.astype(np.float32) / 255.0)[..., None].repeat(3, -1)
    x = (x - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def ensure_npy() -> None:
    """Expand dataset.npz to .npy once so DataLoader workers can memory-map it."""
    if not (DATA / "images.npy").exists():
        d = np.load(DATA / "dataset.npz")
        np.save(DATA / "images.npy", d["images"])
        np.save(DATA / "labels.npy", d["labels"])


class SegSet(Dataset):
    """Holds only indices; each worker memory-maps the arrays (cheap to spawn on Windows)."""

    def __init__(self, idx, size, train):
        self.idx, self.size = idx, size
        self.aug = augment(size) if train else None
        self.images = self.labels = None

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        if self.images is None:
            self.images = np.load(DATA / "images.npy", mmap_mode="r")
            self.labels = np.load(DATA / "labels.npy", mmap_mode="r")
        k = self.idx[i]
        img, lab = np.array(self.images[k]), np.array(self.labels[k])
        if img.shape[0] != self.size:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
            lab = cv2.resize(lab, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        if self.aug is not None:
            o = self.aug(image=img, mask=lab)
            img, lab = o["image"], o["mask"]
        return to_tensor(img), torch.from_numpy(lab.astype(np.int64))


def seg_loss(logits, lab, kind: str):
    valid = (lab != 255).float()
    tgt = (lab == 1).float()
    logits = logits[:, 0]
    if kind == "focal_dice":
        bce = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
        p_t = torch.exp(-bce)
        pix = ((1 - p_t) ** 2 * bce * 4)
    else:
        pix = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
    pix_loss = (pix * valid).sum() / valid.sum().clamp(min=1)
    prob = torch.sigmoid(logits) * valid
    inter = (prob * tgt).sum((1, 2))
    denom = prob.sum((1, 2)) + tgt.sum((1, 2))
    # Per-image soft Dice; negatives (empty target) contribute through the pixel term only.
    has_pos = (tgt.sum((1, 2)) > 0).float()
    dice = 1 - (2 * inter + 1) / (denom + 1)
    dice_loss = (dice * has_pos).sum() / has_pos.sum().clamp(min=1)
    return pix_loss + dice_loss


@torch.no_grad()
def predict(model, images, idx, size, device, tta: str) -> np.ndarray:
    model.eval()
    out = np.zeros((len(idx), images.shape[1], images.shape[2]), np.float16)
    for j, k in enumerate(idx):
        img = images[k]
        scales = [1.0] if tta == "none" else [0.875, 1.0, 1.125]
        acc = np.zeros(img.shape, np.float32)
        for s in scales:
            sz = int(round(size * s / 32)) * 32
            im = cv2.resize(img, (sz, sz), interpolation=cv2.INTER_AREA)
            x = to_tensor(im)[None].to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                p = torch.sigmoid(model(x).float())[0, 0].cpu().numpy()
            acc += cv2.resize(p, img.shape[::-1], interpolation=cv2.INTER_LINEAR)
        out[j] = acc / len(scales)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", default="unet")
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--weights", default="imagenet")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--loss", default="bce_dice", choices=["bce_dice", "focal_dice"])
    ap.add_argument("--labels", default="all", choices=["all", "source_only"])
    ap.add_argument("--tta", default="none", choices=["none", "scale"])
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    run_dir = DATA / "runs" / args.name
    (run_dir / "oof").mkdir(parents=True, exist_ok=True)
    wdir = ROOT / "models" / "v3"
    wdir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    ensure_npy()
    images = np.load(DATA / "images.npy", mmap_mode="r")
    df = pd.read_csv(DATA / "dataset.csv", dtype={"patient": str})
    trainable = df.status.isin(["labeled", "negative"])
    if args.labels == "source_only":
        trainable &= (df.kind == "source") | (df.status == "negative")
    device = "cuda"

    for k in [int(f) for f in args.folds.split(",")]:
        done = run_dir / "oof" / f"fold{k}.npz"
        if done.exists():
            print(f"fold {k} done, skip")
            continue
        torch.manual_seed(args.seed + k)
        np.random.seed(args.seed + k)
        tr = np.where(trainable & (df.fold != k) & (df.fold >= 0))[0]
        te = np.where(df.fold == k)[0]
        dl = DataLoader(SegSet(tr, args.size, True), batch_size=args.bs, shuffle=True,
                        num_workers=args.workers, drop_last=True, persistent_workers=True, pin_memory=True)
        model = smp.create_model(args.arch, encoder_name=args.encoder, encoder_weights=args.weights,
                                 in_channels=3, classes=1).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        steps = args.epochs * len(dl)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
        scaler = torch.amp.GradScaler()
        hist = []
        t0 = time.time()
        for ep in range(args.epochs):
            model.train()
            tot, n = 0.0, 0
            for x, y in dl:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(x)
                loss = seg_loss(logits.float(), y, args.loss)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                if math.isfinite(loss.item()):
                    tot += loss.item() * len(x)
                    n += len(x)
            hist.append(dict(epoch=ep + 1, loss=tot / max(n, 1), sec=time.time() - t0))
            print(f"[{args.name}] fold {k} ep {ep + 1}/{args.epochs} loss {tot / max(n, 1):.4f} "
                  f"{time.time() - t0:.0f}s", flush=True)
        torch.save(model.state_dict(), wdir / f"{args.name}_fold{k}.pt")
        pd.DataFrame(hist).to_csv(run_dir / f"history_fold{k}.csv", index=False)
        probs = predict(model, images, te, args.size, device, args.tta)
        np.savez_compressed(done, stems=df.stem.values[te], probs=probs)
        print(f"fold {k}: train {len(tr)} imgs, predicted {len(te)} imgs, {time.time() - t0:.0f}s", flush=True)
        del model, opt, dl
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
