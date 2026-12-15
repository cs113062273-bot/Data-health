"""把 Hao v3 集成分割（out-of-fold）的腫瘤 mask 轉到學長 seg512 的座標（補正方形再縮放到 512），
讓學長的 MVI 流程（14、17）可以直接改用 v3 的腫瘤範圍。

輸入：results/hao_v3/.../v3_unified/predictions/masks/<stem>.png（原圖尺寸，255 = 腫瘤）
      hcc-lr-vs-lt/data_clean/seg512/meta.csv（學長 11_seg_prepare.py 的輸出，含 pad/scale）
輸出：hcc-lr-vs-lt/data_clean/seg512/pred_v3.npy（uint8，0/255，順序同 meta.csv）
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
V3 = ROOT / "results/hao_v3/hao-2d-pipeline/output/v3_unified/predictions/masks"
SEG = ROOT / "hcc-lr-vs-lt/data_clean/seg512"
SIZE = 512


def to_square(a: np.ndarray) -> np.ndarray:
    h, w = a.shape
    s = max(h, w)
    canvas = np.zeros((s, s), np.uint8)
    top, left = (s - h) // 2, (s - w) // 2
    canvas[top:top + h, left:left + w] = a
    return np.asarray(Image.fromarray(canvas).resize((SIZE, SIZE), Image.BILINEAR))


def main() -> None:
    meta = pd.read_csv(SEG / "meta.csv", dtype={"patient": str})
    Y = np.load(SEG / "masks.npy")
    out = np.zeros((len(meta), SIZE, SIZE), np.uint8)
    bad = 0
    for i, r in meta.iterrows():
        m = np.asarray(Image.open(V3 / f"{r.stem}.png").convert("L"))
        if m.shape != (r.orig_h, r.orig_w):
            bad += 1
            m = np.asarray(Image.fromarray(m).resize((int(r.orig_w), int(r.orig_h)), Image.NEAREST))
        out[i] = np.where(to_square(m) > 127, 255, 0)
    np.save(SEG / "pred_v3.npy", out)
    # 對齊檢查：和學長的標註在 512 空間算 Dice（忽略區不計）
    d = []
    for i in range(len(meta)):
        valid = Y[i] != 255
        p, g = (out[i] > 127) & valid, (Y[i] == 1)
        d.append(2 * (p & g).sum() / max(p.sum() + g.sum(), 1))
    d = np.array(d)
    src = meta.is_source.values
    print(f"saved {out.shape}; size mismatches {bad}")
    print(f"Dice vs labels (512): reviewed median {np.median(d[src]):.3f} mean {d[src].mean():.3f}; "
          f"all median {np.median(d):.3f} mean {d.mean():.3f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
