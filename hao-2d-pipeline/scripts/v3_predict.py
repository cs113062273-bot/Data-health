"""v3 final predictions on all 919 images with the chosen ensemble.

For every image:
- If it belongs to a CV fold, the out-of-fold probability is used (a model that never
  saw that patient), so these masks are fair for downstream feature work.
- Otherwise (patients 81, 202) all fold models of every member are averaged.

Outputs (output/v3_unified/predictions/):
  masks/<stem>.png       binary tumour mask, original image size (255 = tumour)
  prob/<stem>.png        tumour probability x255, original size
  overlays/<stem>.jpg    red outline on the image (yellow = reference, if any)
  predictions.csv        per image: area, components, max prob, source of prediction

Example
  python scripts/v3_predict.py --members unet_r34 upp_effb3 --thr 0.5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as nd

from v3_evaluate import DATA, ROOT, grid_to_full, load_oof, postprocess, read_png


def fold_model_probs(members: list[str], stems_idx: list[int]) -> dict[str, np.ndarray]:
    import segmentation_models_pytorch as smp
    import torch
    from v3_train import predict

    d = np.load(DATA / "dataset.npz")
    images = d["images"]
    df = pd.read_csv(DATA / "dataset.csv", dtype={"patient": str})
    acc: dict[str, np.ndarray] = {}
    for name in members:
        cfg = json.loads((DATA / "runs" / name / "config.json").read_text())
        for wf in sorted((ROOT / "models" / "v3").glob(f"{name}_fold*.pt")):
            model = smp.create_model(cfg["arch"], encoder_name=cfg["encoder"], encoder_weights=None,
                                     in_channels=3, classes=1).cuda()
            model.load_state_dict(torch.load(wf, map_location="cuda"))
            n_folds = len(list((ROOT / "models" / "v3").glob(f"{name}_fold*.pt")))
            probs = predict(model, images, stems_idx, cfg["size"], "cuda", cfg.get("tta", "none"))
            for k, p in zip(stems_idx, probs):
                s = df.stem[k]
                acc[s] = acc.get(s, 0) + p.astype(np.float32) / (n_folds * len(members))
    return acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--min-frac", type=float, default=0.0)
    args = ap.parse_args()

    out = DATA / "predictions"
    for sub in ("masks", "prob", "overlays"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA / "dataset.csv", dtype={"patient": str})
    oof = load_oof(args.members)
    missing = [i for i, s in enumerate(df.stem) if s not in oof]
    full = fold_model_probs(args.members, missing) if missing else {}

    rows = []
    for _, r in df.iterrows():
        src = "out_of_fold" if r.stem in oof else "all_fold_ensemble"
        p = grid_to_full(oof[r.stem] if r.stem in oof else full[r.stem], r)
        m = postprocess(p >= args.thr, args.min_frac)
        cv2.imencode(".png", (m * 255).astype(np.uint8))[1].tofile(str(out / "masks" / f"{r.stem}.png"))
        cv2.imencode(".png", np.clip(p * 255, 0, 255).astype(np.uint8))[1].tofile(str(out / "prob" / f"{r.stem}.png"))
        img = cv2.imdecode(np.fromfile(str(ROOT.parent / r.image_file), np.uint8), cv2.IMREAD_COLOR)
        ref = read_png(DATA / "reference_full" / f"{r.stem}.png")
        if ref is not None and ref.any():
            c, _ = cv2.findContours(ref.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, c, -1, (0, 255, 255), 1)
        c, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, c, -1, (0, 0, 255), 2)
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(out / "overlays" / f"{r.stem}.jpg"))
        lab, n = nd.label(m)
        rows.append(dict(stem=r.stem, patient=r.patient, status=r.status, prediction_source=src,
                         tumour_px=int(m.sum()), tumour_frac_of_image=float(m.mean()), components=int(n),
                         max_prob=float(p.max())))
    pd.DataFrame(rows).to_csv(out / "predictions.csv", index=False, encoding="utf-8-sig")
    (out / "ensemble.json").write_text(json.dumps(vars(args), indent=2))
    print(pd.DataFrame(rows).groupby(["status", "prediction_source"]).size())


if __name__ == "__main__":
    main()
