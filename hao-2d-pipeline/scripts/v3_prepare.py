"""v3 unified dataset: Hao's 919 images + minhanh's 2026-11-20 mask package.

Steps per image
1. Load the image (package JPG when present, so masks align; otherwise Hao's PNG).
2. Paint out coloured annotations (green / blue arrows point at tumours -> shortcut).
3. Crop to the body (largest bright component) and letterbox to SIZE x SIZE.
4. Build the label on the same grid: 0 background, 1 tumour, 255 ignore.

Label rules
- Tumour = OR of masks with used_as_training_label = True (index.csv).
- Masks that exist but are not training labels (QC-flagged propagation) become
  ignore regions (dilated), so a second tumour is never taught as background.
- Images of a tumour patient with no training mask at all: unlabeled (not trained on).
- The 4 "notumor" patients (09, 149, 171, 209): all their images are negatives.
- Patient 81 (no liver on slice) and 202 (needs another slice): excluded.

Output: output/v3_unified/dataset.npz + dataset.csv (one row per image).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PKG = ROOT.parent / "hcc_masks_2026-11-20" / "hcc_masks_2026-11-20"
NOTUMOR = {"09", "149", "171", "209"}
EXCLUDED = {"81", "202"}


def read_rgb(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), np.uint8)  # works with non-ASCII paths
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE) > 127


def clean_gray(rgb: np.ndarray) -> tuple[np.ndarray, int]:
    """Gray image with coloured overlay pixels inpainted. Returns (gray, n_coloured)."""
    a = rgb.astype(np.int16)
    chroma = a.max(2) - a.min(2)
    colored = (chroma > 40).astype(np.uint8)
    n = int(colored.sum())
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if n:
        colored = cv2.dilate(colored, np.ones((5, 5), np.uint8), iterations=1)
        gray = cv2.inpaint(gray, colored, 5, cv2.INPAINT_TELEA)
    return gray, n


def body_box(gray: np.ndarray, margin: float = 0.03) -> tuple[int, int, int, int]:
    """Bounding box (y0, y1, x0, x1) of the largest bright component (the body)."""
    h, w = gray.shape
    bw = (cv2.GaussianBlur(gray, (5, 5), 0) > 25).astype(np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    if n <= 1:
        return 0, h, 0, w
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bwid, bhei = stats[k, :4]
    if bwid * bhei < 0.15 * h * w:  # implausible body -> keep the whole image
        return 0, h, 0, w
    m = int(round(margin * max(h, w)))
    return max(0, y - m), min(h, y + bhei + m), max(0, x - m), min(w, x + bwid + m)


def letterbox_params(h: int, w: int, size: int) -> tuple[float, int, int]:
    s = size / max(h, w)
    nh, nw = int(round(h * s)), int(round(w * s))
    return s, (size - nh) // 2, (size - nw) // 2


def to_grid(arr: np.ndarray, box, size: int, interp) -> np.ndarray:
    y0, y1, x0, x1 = box
    crop = arr[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    s, py, px = letterbox_params(h, w, size)
    nh, nw = int(round(h * s)), int(round(w * s))
    out = np.zeros((size, size), arr.dtype)
    out[py:py + nh, px:px + nw] = cv2.resize(crop, (nw, nh), interpolation=interp)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, default=DEFAULT_PKG)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--out", type=Path, default=ROOT / "output" / "v3_unified")
    args = ap.parse_args()
    pkg, size = args.package, args.size
    args.out.mkdir(parents=True, exist_ok=True)

    audit = pd.read_csv(ROOT / "output/image_audit/images.csv")
    audit["stem"] = audit["source"].str.rsplit(".", n=1).str[0]
    idx = pd.read_csv(pkg / "index.csv", dtype={"patient": str})
    pts = pd.read_csv(pkg / "patients.csv", dtype={"patient": str})
    answer = dict(zip(pts.patient, pts.doctor_round1_answer.fillna("blank")))
    folds = json.loads((ROOT / "output/crossval_v2/folds_frozen.json").read_text())["fold_of_patient"]
    folds = {str(int(k)).zfill(2) if int(k) < 10 else str(int(k)): v for k, v in folds.items()}

    rows, imgs, labs = [], [], []
    for _, a in audit.sort_values("stem").iterrows():
        stem = a.stem
        patient = stem.split("-")[0]
        pkg_img = pkg / "images" / f"{stem}.jpg"
        src = pkg_img if pkg_img.exists() else ROOT / "output/image_audit" / a.png
        rgb = read_rgb(src)
        gray, n_col = clean_gray(rgb)
        h, w = gray.shape
        box = body_box(gray)

        m_idx = idx[idx.stem == stem]
        tumour = np.zeros((h, w), bool)
        ignore = np.zeros((h, w), bool)
        for _, r in m_idx.iterrows():
            m = read_mask(pkg / r.mask_file)
            if m.shape != (h, w):
                raise RuntimeError(f"mask/image size mismatch {stem}: {m.shape} vs {(h, w)}")
            if r.used_as_training_label:
                tumour |= m
            else:
                ignore |= cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        ignore &= ~tumour

        source_rows = m_idx[m_idx.kind == "source"]
        if patient in EXCLUDED:
            status = "excluded"
        elif patient in NOTUMOR:
            status = "negative"
        elif tumour.any():
            status = "labeled"
        else:
            status = "unlabeled"
        is_source = bool(len(source_rows)) or (patient in NOTUMOR and stem == pts.set_index("patient").slice_reviewed.get(patient))
        sources = sorted(set(m_idx[m_idx.used_as_training_label].label_source))

        lab = np.zeros((h, w), np.uint8)
        lab[tumour] = 1
        lab[ignore] = 255
        if status not in ("labeled", "negative"):
            lab[:] = 255

        imgs.append(to_grid(gray, box, size, cv2.INTER_AREA))
        labs.append(to_grid(lab, box, size, cv2.INTER_NEAREST))
        np_full = tumour  # full-resolution reference kept on disk for evaluation
        if status == "labeled" or status == "negative":
            ref_dir = args.out / "reference_full"
            ref_dir.mkdir(exist_ok=True)
            cv2.imencode(".png", (np_full * 255).astype(np.uint8))[1].tofile(str(ref_dir / f"{stem}.png"))
            if ignore.any():
                cv2.imencode(".png", (ignore * 255).astype(np.uint8))[1].tofile(str(ref_dir / f"{stem}_ignore.png"))
        rows.append(dict(
            stem=stem, patient=patient, fold=folds.get(patient, -1), status=status,
            is_reviewed_slice=bool(is_source), doctor_answer=answer.get(patient, ""),
            label_source="+".join(sources) if sources else ("notumor" if status == "negative" else ""),
            kind="source" if len(source_rows) else ("propagated" if len(m_idx) else ""),
            image_file=str(src.relative_to(ROOT.parent)).replace("\\", "/"),
            h=h, w=w, box_y0=box[0], box_y1=box[1], box_x0=box[2], box_x1=box[3],
            colored_pixels=n_col, tumour_px=int(tumour.sum()), ignore_px=int(ignore.sum()),
        ))

    df = pd.DataFrame(rows)
    np.savez_compressed(args.out / "dataset.npz", images=np.stack(imgs), labels=np.stack(labs), size=size)
    df.to_csv(args.out / "dataset.csv", index=False, encoding="utf-8-sig")
    print(df.status.value_counts().to_string())
    print("reviewed slices labeled:", int(((df.status == "labeled") & df.is_reviewed_slice).sum()))
    print("images with coloured overlays painted out:", int((df.colored_pixels > 0).sum()))
    print("patients with fold -1 among trainable:", df[(df.fold < 0) & df.status.isin(["labeled", "negative"])].patient.unique())


if __name__ == "__main__":
    main()
