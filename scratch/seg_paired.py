import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "C:/Users/chinh/Desktop/Data-health/src/fusion")
import numpy as np, pandas as pd
import imaging_fusion as IF
sys.stdout.reconfigure(encoding="utf-8")
meta = pd.read_csv(IF.SEG / "meta.csv", dtype={"patient": str})
X, Y = np.load(IF.SEG / "images.npy"), np.load(IF.SEG / "masks.npy")
M = IF.mask_sources(meta, X, Y)
ref = Y > 0
rows = []
for k in ("v3", "sf"):
    p = M[k] > 0
    inter = (p & ref).reshape(len(meta), -1).sum(1); ps = p.reshape(len(meta), -1).sum(1); rs = ref.reshape(len(meta), -1).sum(1)
    dice = 2 * inter / np.maximum(ps + rs, 1)
    prec = np.where(ps > 0, inter / np.maximum(ps, 1), np.nan)
    rec = inter / np.maximum(rs, 1)
    rows.append(pd.DataFrame({"m": k, "patient": meta.patient, "src": meta.is_source.astype(bool), "dice": dice, "prec": prec, "rec": rec, "det": (inter > 0).astype(float)}))
d = pd.concat(rows)
rng = np.random.default_rng(42)
for lab, sub in [("代表切片", d[d.src]), ("全部切片", d)]:
    w = sub.pivot_table(index=["patient", sub.groupby(["m"]).cumcount()], columns="m", values=["dice", "prec", "rec", "det"])
    print(f"\n== {lab}: n slices {len(w)}, patients {w.index.get_level_values(0).nunique()}")
    pts = w.index.get_level_values(0).unique().to_numpy()
    g = {p: w.loc[p] for p in pts}
    for met in ["dice", "prec", "rec", "det"]:
        a, b = w[(met, "v3")], w[(met, "sf")]
        diffs = []
        for _ in range(2000):
            s = rng.choice(pts, len(pts))
            bb = pd.concat([g[p] for p in s])
            diffs.append(np.nanmean(bb[(met, "v3")]) - np.nanmean(bb[(met, "sf")]))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        print(f"{met}: v3 {np.nanmean(a):.3f} | SegFormer {np.nanmean(b):.3f} | diff {np.nanmean(a)-np.nanmean(b):+.3f} ({lo:+.3f} to {hi:+.3f})" + (f" | median v3 {np.nanmedian(a):.3f} sf {np.nanmedian(b):.3f}" if met=="dice" else ""))
    better = ((w[("dice","v3")] - w[("dice","sf")]) > 0.05).sum(); worse = ((w[("dice","v3")] - w[("dice","sf")]) < -0.05).sum()
    print(f"per-slice: v3 better {better}, similar {len(w)-better-worse}, worse {worse}")
