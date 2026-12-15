"""Score the U-Net predictions shipped in the mask package (model_pred/) with the v3 evaluator.

The package says these come from minhanh's 5-fold ensemble on all images, so for
images that were in its training folds they are NOT out-of-fold: treat the result as
an optimistic upper reference, not a fair comparison. The fair comparison is the
retrained minhanh recipe (run "mh_recipe") on Hao's frozen folds.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd

from v3_evaluate import DATA, PKG, evaluate
from v3_prepare import to_grid


def main() -> None:
    df = pd.read_csv(DATA / "dataset.csv", dtype={"patient": str})
    size = int(np.load(DATA / "dataset.npz")["size"])
    probs = {}
    for _, r in df[df.status.isin(["labeled", "negative"])].iterrows():
        f = PKG / "model_pred" / f"{r.stem}.png"
        if not f.exists():
            continue
        p = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        box = (int(r.box_y0), int(r.box_y1), int(r.box_x0), int(r.box_x1))
        probs[r.stem] = to_grid(p, box, size, cv2.INTER_LINEAR)
    per, summ = evaluate([], 0.5, 0.0, probs=probs)
    out = DATA / "eval" / "package_model_pred_not_oof"
    out.mkdir(parents=True, exist_ok=True)
    per.to_csv(out / "per_image.csv", index=False, encoding="utf-8-sig")
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps({k: {kk: v[kk] for kk in ("n_images", "dice_mean", "dice_median")} for k, v in summ.items()
                      if "dice_mean" in v}, indent=1))


if __name__ == "__main__":
    main()
