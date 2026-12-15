"""List the slices where the final v3 model and the reference disagree, for the doctor.

Cases (doctor-reviewed slices only, where the reference is the doctor's own answer):
- missed:        reference tumour, model predicts nothing on it (Dice < 0.1, no overlap)
- other_region:  model predicts a region elsewhere and misses the reference; this is
                 either a model error or a second lesion that the reference left out
- partial:       overlap but Dice < 0.5 (edge disagreement)
- extra_region:  good overlap but an additional predicted component elsewhere
Plus all images of the 4 no-tumour patients where the model predicts something.

Writes output/v3_unified/review_v3/review_list.csv and side-by-side images
(left: reference in yellow, right: model in red) under review_v3/img/.

Example
  python scripts/v3_review_list.py --eval unet_r34__unet_cnxt
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import pandas as pd

from v3_evaluate import DATA, ROOT, read_png


def draw(img: np.ndarray, m: np.ndarray | None, color) -> np.ndarray:
    img = img.copy()
    if m is not None and m.any():
        c, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, c, -1, color, 2)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True, help="folder name under output/v3_unified/eval/")
    args = ap.parse_args()
    per = pd.read_csv(DATA / "eval" / args.eval / "per_image.csv", dtype={"patient": str})
    df = pd.read_csv(DATA / "dataset.csv", dtype={"patient": str}).set_index("stem")
    rev = per[per.is_reviewed_slice & (per.status == "labeled")].copy()

    def case(r) -> str | None:
        if r.dice < 0.1:
            return "other_region" if r.pred_px > 0 else "missed"
        if r.dice < 0.5:
            return "partial"
        if r.fp_components > 0:
            return "extra_region"
        return None

    rev["case"] = rev.apply(case, axis=1)
    neg = per[(per.status == "negative") & (per.pred_px > 0)].copy()
    neg["case"] = "prediction_on_no_tumour_patient"
    out = pd.concat([rev[rev.case.notna()], neg])
    order = {"missed": 0, "other_region": 1, "prediction_on_no_tumour_patient": 2, "partial": 3, "extra_region": 4}
    out = out.sort_values(["case", "dice"], key=lambda s: s.map(order) if s.name == "case" else s)

    d = DATA / "review_v3"
    (d / "img").mkdir(parents=True, exist_ok=True)
    for f in (d / "img").glob("*.jpg"):
        f.unlink()
    for _, r in out.iterrows():
        row = df.loc[r.stem]
        img = cv2.imdecode(np.fromfile(str(ROOT.parent / row.image_file), np.uint8), cv2.IMREAD_COLOR)
        ref = read_png(DATA / "reference_full" / f"{r.stem}.png")
        pred = read_png(DATA / "predictions" / "masks" / f"{r.stem}.png")
        pair = np.hstack([draw(img, ref, (0, 255, 255)), draw(img, pred, (0, 0, 255))])
        s = 1400 / pair.shape[1]
        pair = cv2.resize(pair, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cv2.putText(pair, f"{r.stem}  {r.case}  Dice {r.dice:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2)
        cv2.imencode(".jpg", pair, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(d / "img" / f"{r.stem}.jpg"))
    cols = ["stem", "patient", "case", "label_source", "dice", "pred_px", "ref_px", "fp_components"]
    out[cols].assign(image=lambda x: "img/" + x.stem + ".jpg", doctor_decision="").to_csv(
        d / "review_list.csv", index=False, encoding="utf-8-sig")
    print(out.case.value_counts().to_string())


if __name__ == "__main__":
    main()
