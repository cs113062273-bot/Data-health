"""Evaluate v3 OOF predictions (single runs or ensembles) at full image resolution.

Metrics follow the proposal (3.7.2): Dice, IoU, HD95 (original-image pixels), plus
lesion hit rate, false-positive components and negative-slice behaviour.
Primary set: the doctor-reviewed slices (Method A ticked by the doctor, or the
doctor's circle refined by SAM). Patient-level bootstrap 95% CI.

Example
  python scripts/v3_evaluate.py unet_r34 upp_effb4 "unet_r34+upp_effb4"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as nd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "output" / "v3_unified"
PKG = ROOT.parent / "hcc_masks_2026-11-20" / "hcc_masks_2026-11-20"


def load_oof(names: list[str]) -> dict[str, np.ndarray]:
    acc: dict[str, np.ndarray] = {}
    for name in names:
        for f in sorted((DATA / "runs" / name / "oof").glob("fold*.npz")):
            z = np.load(f, allow_pickle=True)
            for s, p in zip(z["stems"], z["probs"]):
                acc[s] = acc.get(s, 0) + p.astype(np.float32) / len(names)
    return acc


def grid_to_full(p: np.ndarray, r) -> np.ndarray:
    """Invert body crop + letterbox: SIZE grid -> original image size."""
    size = p.shape[0]
    y0, y1, x0, x1 = int(r.box_y0), int(r.box_y1), int(r.box_x0), int(r.box_x1)
    h, w = y1 - y0, x1 - x0
    s = size / max(h, w)
    nh, nw = int(round(h * s)), int(round(w * s))
    py, px = (size - nh) // 2, (size - nw) // 2
    crop = cv2.resize(p[py:py + nh, px:px + nw], (w, h), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((int(r.h), int(r.w)), np.float32)
    out[y0:y1, x0:x1] = crop
    return out


def read_png(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE) > 127


def hd95(a: np.ndarray, b: np.ndarray) -> float:
    if not a.any() or not b.any():
        return float("nan")
    ea = a & ~nd.binary_erosion(a)
    eb = b & ~nd.binary_erosion(b)
    da = nd.distance_transform_edt(~eb)[ea]
    db = nd.distance_transform_edt(~ea)[eb]
    return float(np.percentile(np.concatenate([da, db]), 95))


def postprocess(m: np.ndarray, min_frac: float) -> np.ndarray:
    if min_frac <= 0 or not m.any():
        return m
    lab, n = nd.label(m)
    sizes = nd.sum(m, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.where(sizes >= min_frac * m.size)[0])
    return keep


MIN_LESION_FRAC = 0.0002  # components below 0.02% of the image (~200 px) are SAM fragments, not lesions


def components(m: np.ndarray) -> list[np.ndarray]:
    lab, n = nd.label(m)
    if not n:
        return []
    sizes = nd.sum(m, lab, range(1, n + 1))
    return [lab == i + 1 for i in np.where(sizes >= MIN_LESION_FRAC * m.size)[0]]


def score_image(pred: np.ndarray, ref: np.ndarray, ign: np.ndarray | None) -> dict:
    if ign is not None:
        pred = pred & ~ign
    inter = (pred & ref).sum()
    ps, rs = pred.sum(), ref.sum()
    fp = sum(1 for c in components(pred) if not ref[c].any())
    rc = components(ref)
    rn = len(rc)
    hit_l = sum(1 for c in rc if pred[c].any())
    return dict(dice=2 * inter / (ps + rs) if ps + rs else 1.0, iou=inter / (ps + rs - inter) if ps + rs else 1.0,
                hd95=hd95(pred, ref), hit=bool(inter > 0), lesions=rn, lesions_hit=hit_l,
                fp_components=fp, pred_px=int(ps), ref_px=int(rs))


def bootstrap(df: pd.DataFrame, col: str, n: int = 2000, seed: int = 0) -> list[float]:
    g = df.groupby("patient")[col].mean().values
    rng = np.random.default_rng(seed)
    bs = [rng.choice(g, len(g)).mean() for _ in range(n)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def summarise(per: pd.DataFrame) -> dict:
    out = {}
    rev = per[per.is_reviewed_slice & (per.status == "labeled")]
    sets = {
        "reviewed_all": rev,
        "reviewed_methodA_doctor_ticked": rev[rev.label_source.str.contains("methodA")],
        "reviewed_doctor_circle_SAM": rev[rev.label_source.str.contains("circle")],
        "propagated_labeled": per[(~per.is_reviewed_slice) & (per.status == "labeled")],
        "all_labeled": per[per.status == "labeled"],
    }
    for k, s in sets.items():
        if not len(s):
            continue
        out[k] = dict(n_images=len(s), n_patients=int(s.patient.nunique()),
                      dice_mean=float(s.dice.mean()), dice_median=float(s.dice.median()),
                      dice_patient_ci95=bootstrap(s, "dice"), iou_mean=float(s.iou.mean()),
                      hd95_median_px=float(s.hd95.median()), image_hit_rate=float(s.hit.mean()),
                      lesion_detection=float(s.lesions_hit.sum() / max(s.lesions.sum(), 1)),
                      dice_below_0_1=int((s.dice < 0.1).sum()), fp_components_per_image=float(s.fp_components.mean()))
    neg = per[per.status == "negative"]
    if len(neg):
        out["negatives"] = dict(n_images=len(neg), images_with_any_prediction=int((neg.pred_px > 0).sum()),
                                median_pred_px=float(neg.pred_px.median()))
    return out


def evaluate(names: list[str], thr: float, min_frac: float, tag: str | None = None, probs=None) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(DATA / "dataset.csv", dtype={"patient": str})
    probs = probs if probs is not None else load_oof(names)
    rows = []
    for _, r in df[df.status.isin(["labeled", "negative"])].iterrows():
        if r.stem not in probs:
            continue
        p = grid_to_full(probs[r.stem], r)
        pred = postprocess(p >= thr, min_frac)
        ref = read_png(DATA / "reference_full" / f"{r.stem}.png")
        ign = read_png(DATA / "reference_full" / f"{r.stem}_ignore.png")
        rows.append({**r[["stem", "patient", "fold", "status", "is_reviewed_slice", "label_source", "kind"]].to_dict(),
                     **score_image(pred, ref, ign)})
    per = pd.DataFrame(rows)
    return per, summarise(per)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run names; join with + for an ensemble")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--min-frac", type=float, default=0.0)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    table = []
    for spec in args.runs:
        names = spec.split("+")
        per, summ = evaluate(names, args.thr, args.min_frac)
        r = summ["reviewed_all"]
        table.append(dict(model=spec, n=r["n_images"], dice=round(r["dice_mean"], 4), median=round(r["dice_median"], 4),
                          ci=[round(x, 3) for x in r["dice_patient_ci95"]],
                          A=round(summ["reviewed_methodA_doctor_ticked"]["dice_mean"], 4),
                          circle=round(summ["reviewed_doctor_circle_SAM"]["dice_mean"], 4),
                          prop=round(summ["propagated_labeled"]["dice_mean"], 4),
                          hd95=round(r["hd95_median_px"], 1), lesion_det=round(r["lesion_detection"], 3),
                          fp=round(summ["all_labeled"]["fp_components_per_image"], 3),
                          neg_fp=summ.get("negatives", {}).get("images_with_any_prediction")))
        if args.save:
            out = DATA / "eval" / spec.replace("+", "__")
            out.mkdir(parents=True, exist_ok=True)
            per.to_csv(out / "per_image.csv", index=False, encoding="utf-8-sig")
            (out / "summary.json").write_text(json.dumps(dict(thr=args.thr, min_frac=args.min_frac, **summ), indent=2))
    print(pd.DataFrame(table).to_string(index=False))


if __name__ == "__main__":
    main()
