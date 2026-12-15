"""Re-run saved v3 fold models on their held-out fold with test-time augmentation.

Writes runs/<name>_tta/oof/fold{k}.npz so v3_evaluate.py can score it like any run.
Still out-of-fold: fold k's model only predicts fold k's patients.

Example
  python scripts/v3_reoof.py --name unet_r34
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch

from v3_train import DATA, ROOT, ensure_npy, predict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--tta", default="scale")
    args = ap.parse_args()
    cfg = json.loads((DATA / "runs" / args.name / "config.json").read_text())
    out = DATA / "runs" / f"{args.name}_tta" / "oof"
    out.mkdir(parents=True, exist_ok=True)
    (out.parent / "config.json").write_text(json.dumps({**cfg, "tta": args.tta, "source_run": args.name}, indent=2))
    ensure_npy()
    images = np.load(DATA / "images.npy", mmap_mode="r")
    df = pd.read_csv(DATA / "dataset.csv", dtype={"patient": str})
    for k in range(5):
        wf = ROOT / "models" / "v3" / f"{args.name}_fold{k}.pt"
        if not wf.exists() or (out / f"fold{k}.npz").exists():
            continue
        model = smp.create_model(cfg["arch"], encoder_name=cfg["encoder"], encoder_weights=None,
                                 in_channels=3, classes=1).cuda()
        model.load_state_dict(torch.load(wf, map_location="cuda"))
        te = np.where(df.fold == k)[0]
        probs = predict(model, images, te, cfg["size"], "cuda", args.tta)
        np.savez_compressed(out / f"fold{k}.npz", stems=df.stem.values[te], probs=probs)
        print(f"{args.name} fold {k}: {len(te)} imgs re-predicted with tta={args.tta}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
