"""NTR prediction using the tumour masks from the segmentation work on branch `hao`.

Masks: v3 ensemble (SegFormer x2 + U-Net MiT-B2), mostly out-of-fold; the
segmentation models never used outcomes.  Extract them once with

    mkdir -p results/hao_v3
    git archive origin/hao hao-2d-pipeline/output/v3_unified | tar -x -C results/hao_v3

Three approaches, fixed before looking at results; all of them are reported.
"""
import json

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import IMAGE_DIR, RESULTS, load_imaging
from train_clinical import metrics, prepare
from train_image import cv_finetune, cv_frozen, extract, logit, paired_delta

V3 = RESULTS / "hao_v3" / "hao-2d-pipeline" / "output" / "v3_unified"
SIZE = 224


def tumour_roi(path, margin=0.5):
    """Square crop around all predicted tumour, with surrounding liver; None if no mask."""
    rgb = np.array(Image.open(path).convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Paint out the coloured arrows / measurement text drawn on some screenshots.
    coloured = (rgb.max(2).astype(int) - rgb.min(2) > 40).astype(np.uint8)
    if coloured.any():
        gray = cv2.inpaint(gray, cv2.dilate(coloured, np.ones((5, 5), np.uint8)), 3,
                           cv2.INPAINT_TELEA)
    mask = Image.open(V3 / "predictions" / "masks" / f"{path.stem}.png")
    mask = np.array(mask.resize((gray.shape[1], gray.shape[0]), Image.NEAREST)) > 127
    if not mask.any():
        return None
    rows, cols = np.where(mask)
    cy, cx = (rows.min() + rows.max()) // 2, (cols.min() + cols.max()) // 2
    side = max(int(max(np.ptp(rows), np.ptp(cols)) * (1 + 2 * margin)), 64)
    padded = np.pad(gray, side)
    top, left = cy + side - side // 2, cx + side - side // 2
    crop = padded[top:top + side, left:left + side]
    return np.array(Image.fromarray(crop).resize((SIZE, SIZE), Image.Resampling.LANCZOS))


def load_rois(patient_ids):
    images, owner = [], []
    for path in sorted(IMAGE_DIR.glob("*.jpg")):
        patient = int(path.stem.split("-")[0])
        if patient in set(patient_ids):
            roi = tumour_roi(path)
            if roi is not None:
                images.append(roi)
                owner.append(patient)
    return torch.from_numpy(np.stack(images)), np.array(owner)


def mask_features(patient_ids):
    """Patient-level summary (mean/max/min over phases) of the 2D tumour features."""
    f = pd.read_csv(V3 / "features" / "image_features.csv")
    f = f[f["mask"] == "pred"]
    cols = [c for c in f.select_dtypes("number").columns
            if c not in ("patient", "is_reviewed_slice")]
    agg = f.groupby("patient")[cols].agg(["mean", "max", "min"])
    return agg.reindex(patient_ids).to_numpy(float), len(cols) * 3


def handcrafted_head():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.02, max_iter=5000, class_weight="balanced"))


def main():
    d = load_imaging()
    d = d[d.ntr.notna()].reset_index(drop=True)
    images, owner = load_rois(d.patient_id)
    d = d[d.patient_id.isin(owner)].reset_index(drop=True)
    ids, y = d.patient_id.to_numpy(), d.ntr.to_numpy().astype(int)
    print(f"{len(d)} patients, {y.sum()} NTR events, {len(images)} tumour crops", flush=True)

    clinical = joblib.load(RESULTS / "clinical_full.joblib")
    p_clin = clinical["model"].predict_proba(prepare(d, clinical["features"]))[:, 1]
    report = {"n": len(d), "events": int(y.sum()), "crops": len(images),
              "clinical_only": metrics(y, p_clin)}
    preds = {"patient_id": ids, "ntr": y, "clinical": p_clin}

    def record(name, p_img, p_fus=None):
        report[name] = {"image_only": metrics(y, p_img)}
        preds[f"{name}_image"] = p_img
        line = f"{name}: image {report[name]['image_only']['auc']:.3f}"
        if p_fus is not None:
            report[name]["clinical_plus_image"] = metrics(y, p_fus)
            report[name]["fusion_minus_clinical"] = paired_delta(y, p_fus, p_clin)
            preds[f"{name}_fusion"] = p_fus
            line += f", fusion {report[name]['clinical_plus_image']['auc']:.3f}"
        print(line, flush=True)

    x, n_features = mask_features(ids)
    print(f"{n_features} handcrafted mask features")
    record("mask_features", *cv_frozen(x, logit(p_clin), y, make_head=handcrafted_head))
    for name in ["resnet50", "convnext_tiny"]:
        feats = extract(images, owner, ids, name)
        record(f"roi_{name}", *cv_frozen(feats, logit(p_clin), y))
    record("roi_resnet18_finetuned", cv_finetune(images, owner, ids, y))

    pd.DataFrame(preds).to_csv(RESULTS / "tumor_predictions.csv", index=False)
    (RESULTS / "tumor_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"clinical only: {report['clinical_only']['auc']:.3f}")
    for name, v in report.items():
        if isinstance(v, dict) and "image_only" in v:
            print(name, "image CI", np.round(v["image_only"]["auc_ci"], 3),
                  v.get("fusion_minus_clinical", ""))


if __name__ == "__main__":
    main()
