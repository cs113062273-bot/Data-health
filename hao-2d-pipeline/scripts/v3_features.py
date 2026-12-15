"""2D tumour features from the v3 masks (proposal 3.4, 2D pilot only).

For every image with a v3 predicted tumour (and, where it exists, the reference mask):
- shape / first-order / GLCM features (same definitions as proposal_aligned_eval.py);
- scale-free features, because screenshots have no HU and no pixel spacing:
  tumour area / body area, tumour-to-ring intensity ratio (ring = band around the
  tumour inside the body), tumour z-score vs ring.
Patient level: largest area fraction, median and range of the tumour/ring ratio across
the patient's images (phases), which is a crude wash-in / washout signal.
Robustness: ICC(2,1) between reference-mask and predicted-mask features on the
doctor-reviewed slices (extends the 26-patient analysis to all reviewed slices).

These are display-grey values, NOT HU: use them for pipeline work and exploration,
not as validated prognostic biomarkers.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from scipy import stats
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import label, regionprops
from v3_evaluate import DATA, ROOT, read_png
from v3_prepare import clean_gray, read_rgb


# --- copied unchanged from proposal_aligned_eval.py (same feature definitions) ---
def first_order(vals):
    hist, _ = np.histogram(vals, bins=32, range=(0, 256))
    p = hist[hist > 0] / hist.sum()
    return dict(fo_mean=float(vals.mean()), fo_std=float(vals.std()), fo_skewness=float(stats.skew(vals)),
                fo_kurtosis=float(stats.kurtosis(vals)), fo_p10=float(np.percentile(vals, 10)),
                fo_p90=float(np.percentile(vals, 90)), fo_entropy=float(-(p * np.log2(p)).sum()))


def shape_feats(mask):
    props = max(regionprops(label(mask)), key=lambda p: p.area)
    area = float(mask.sum()); per = float(sum(p.perimeter for p in regionprops(label(mask))))
    return dict(shape_area_px=area, shape_perimeter_px=per,
                shape_circularity=float(4 * np.pi * area / per ** 2) if per else float('nan'),
                shape_eccentricity=float(props.eccentricity), shape_solidity=float(props.solidity),
                shape_major_axis_px=float(props.axis_major_length), shape_minor_axis_px=float(props.axis_minor_length))


def glcm_feats(gray, mask):
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    g = gray[y0:y1, x0:x1]; mk = mask[y0:y1, x0:x1]
    q = (g.astype(np.int32) * 32 // 256) + 1  # levels 1..32
    q[~mk] = 0
    M = graycomatrix(q.astype(np.uint8), distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                     levels=33, symmetric=True, normed=False).astype(np.float64)
    M = M[1:, 1:, :, :]  # drop pairs touching outside-mask pixels
    s = M.sum(axis=(0, 1), keepdims=True); s[s == 0] = 1; M = M / s
    out = {}
    for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']:
        out[f'glcm_{prop}'] = float(np.nanmean(graycoprops(M, prop)))
    return out


def features(gray, mask):
    vals = gray[mask].astype(np.float64)
    return {**shape_feats(mask), **first_order(vals), **glcm_feats(gray, mask)}


def icc_a1(x, y):
    """ICC(2,1) absolute agreement, two-way random, single rater (Shrout & Fleiss)."""
    Y = np.column_stack([x, y]).astype(float); n, k = Y.shape
    gm = Y.mean(); rm = Y.mean(1); cm = Y.mean(0)
    msr = k * ((rm - gm) ** 2).sum() / (n - 1)
    msc = n * ((cm - gm) ** 2).sum() / (k - 1)
    sse = ((Y - rm[:, None] - cm[None, :] + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    den = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / den) if den else float('nan')

base_features = features


def body_mask(gray: np.ndarray) -> np.ndarray:
    bw = (cv2.GaussianBlur(gray, (5, 5), 0) > 25).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    if n <= 1:
        return np.ones_like(gray, bool)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == k).astype(np.uint8)
    cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnt, -1, 1, -1)
    return filled > 0


def extra_features(gray: np.ndarray, mask: np.ndarray, body: np.ndarray) -> dict:
    width = max(3, int(round(0.02 * np.sqrt(body.sum()))))  # about 2% of body size
    ring = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1,) * 2)) > 0
    ring &= ~mask & body & (gray > 30)
    t = gray[mask].astype(float)
    r = gray[ring].astype(float) if ring.any() else np.array([np.nan])
    n_comp = cv2.connectedComponents(mask.astype(np.uint8))[0] - 1
    return dict(area_frac_body=float(mask.sum() / max(body.sum(), 1)), components=int(n_comp),
                tumour_ring_ratio=float(t.mean() / r.mean()) if np.nanmean(r) > 0 else np.nan,
                tumour_ring_z=float((t.mean() - np.nanmean(r)) / (np.nanstd(r) + 1e-6)))


def main() -> None:
    out = DATA / "features"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA / "dataset.csv", dtype={"patient": str})
    rows = []
    for _, r in df.iterrows():
        pred = read_png(DATA / "predictions" / "masks" / f"{r.stem}.png")
        ref = read_png(DATA / "reference_full" / f"{r.stem}.png")
        todo = [("pred", pred), ("reference", ref)]
        if not any(m is not None and m.sum() >= 10 for _, m in todo):
            continue
        gray, _ = clean_gray(read_rgb(ROOT.parent / r.image_file))
        body = body_mask(gray)
        for kind, m in todo:
            if m is None or m.sum() < 10:
                continue
            rows.append(dict(stem=r.stem, patient=r.patient, status=r.status, is_reviewed_slice=r.is_reviewed_slice,
                             mask=kind, **extra_features(gray, m, body), **base_features(gray, m)))
    feats = pd.DataFrame(rows)
    feats.to_csv(out / "image_features.csv", index=False, encoding="utf-8-sig")

    p = feats[feats["mask"] == "pred"]
    pat = p.groupby("patient").agg(images_with_tumour=("stem", "count"),
                                    max_area_frac_body=("area_frac_body", "max"),
                                    ratio_median=("tumour_ring_ratio", "median"),
                                    ratio_min=("tumour_ring_ratio", "min"),
                                    ratio_max=("tumour_ring_ratio", "max"),
                                    max_components=("components", "max")).reset_index()
    pat["ratio_range_across_phases"] = pat.ratio_max - pat.ratio_min
    pat.to_csv(out / "patient_features.csv", index=False, encoding="utf-8-sig")

    rev = feats[feats.is_reviewed_slice]
    w = rev.pivot_table(index="stem", columns="mask", aggfunc="first")
    cols = [c for c in feats.columns if c not in ("stem", "patient", "status", "is_reviewed_slice", "mask")]
    icc = []
    for c in cols:
        if (c, "pred") not in w or (c, "reference") not in w:
            continue
        pair = w[[(c, "reference"), (c, "pred")]].dropna()
        if len(pair) > 5:
            v = icc_a1(pair.iloc[:, 0].values, pair.iloc[:, 1].values)
            icc.append(dict(feature=c, n=len(pair), icc_2_1=v,
                            agreement="good" if v >= 0.75 else "moderate" if v >= 0.5 else "poor"))
    icc = pd.DataFrame(icc).sort_values("icc_2_1", ascending=False)
    icc.to_csv(out / "feature_robustness_icc_v3.csv", index=False, encoding="utf-8-sig")
    print(f"image rows {len(feats)}, patients {pat.patient.nunique()}")
    print(icc.to_string(index=False))


if __name__ == "__main__":
    main()
