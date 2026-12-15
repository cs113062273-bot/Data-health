"""補充檢查：影像組外部 C-index 的 bootstrap 95% CI，以及各分割來源的邊緣形狀特徵和現有標註的一致性。
輸出：results/fusion/imaging_checks.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

sys.path.insert(0, str(Path(__file__).parent))
import imaging_fusion as F  # noqa: E402


def boot(s, a, b, n=2000):
    rng = np.random.default_rng(F.SEED)
    ca, d = [], []
    for _ in range(n):
        i = rng.integers(0, len(s), len(s))
        x = s.iloc[i]
        if x.E.sum() < 2:
            continue
        c1 = concordance_index(x["T"], -x[a], x["E"])
        c0 = concordance_index(x["T"], -x[b], x["E"]) if b else 0
        ca.append(c1)
        d.append(c1 - c0)
    return np.percentile(ca, [2.5, 97.5]), np.percentile(d, [2.5, 97.5])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    meta = pd.read_csv(F.SEG / "meta.csv", dtype={"patient": str})
    X, Y = np.load(F.SEG / "images.npy"), np.load(F.SEG / "masks.npy")
    masks = F.mask_sources(meta, X, Y)
    meta["pid"] = meta.patient.astype(int)
    rows = []
    for i in meta[meta.is_source].index:
        r = {"pid": meta.pid[i]}
        for tag, M in masks.items():
            r.update({f"{tag}:{k}": v for k, v in F.M14.image_features(X[i], M[i]).items()})
        rows.append(r)
    f = pd.DataFrame(rows).groupby("pid").mean()
    md = ["# 補充檢查\n", "## 邊緣形狀特徵和現有標註的相關（代表切片）\n",
          "| 分割 | 圓度 | 凸度 | 邊緣不規則度 | 平均 |", "|---|---|---|---|---|"]
    for tag in [t for t in masks if t != "ref"]:
        r = [f[f"{tag}:{k}"].corr(f[f"ref:{k}"]) for k in F.SHAPE]
        md.append(f"| {tag} | " + " | ".join(f"{v:.2f}" for v in r) + f" | {np.mean(r):.2f} |")

    q = F.imaging_clinical()
    risks = F.clinical_risks(q)
    clin = F.M14.load_clinical()
    s = clin[["pid", "t", "ntr"]].merge(risks, on="pid").merge(q[["pid", "milan_in"]], on="pid")
    s = s[s.t.notna() & (s.t > 0)].rename(columns={"t": "T", "ntr": "E"}).reset_index(drop=True)
    ref = "學長 MT（來源 X）"
    md += ["\n## 影像組外部 C-index（bootstrap 2,000 次）\n",
           "| 族群 | 模型 | C | 95% CI | 與學長 MT（來源 X）的差 95% CI |", "|---|---|---|---|---|"]
    for name, sub in [("全部", s), ("Milan 內", s[s.milan_in].reset_index(drop=True))]:
        for col in [c for c in risks.columns if c != "pid"]:
            c = concordance_index(sub["T"], -sub[col], sub["E"])
            ci, dci = boot(sub, col, ref if col != ref else None)
            dtxt = "—" if col == ref else f"{c - concordance_index(sub['T'], -sub[ref], sub['E']):+.3f}（{dci[0]:+.3f} 至 {dci[1]:+.3f}）"
            md.append(f"| {name}（n={len(sub)}, NTR {int(sub.E.sum())}） | {col} | {c:.3f} | {ci[0]:.3f}–{ci[1]:.3f} | {dtxt} |")
    (F.OUT / "imaging_checks.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
