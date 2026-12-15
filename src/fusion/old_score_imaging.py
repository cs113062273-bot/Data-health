"""影像組：Old score × v3 影像特徵 → 病理 MVI → NTR。

MVI：L2 logistic，重複分層 5-fold × 20（同 imaging_fusion.py）。設計：
  臨床（學長 CLIN）、臨床＋Old score、臨床＋v3 影像、臨床＋Old score＋v3 影像、Old score 單獨
NTR：大族群訓練的臨床集成（含 Old score，old_score_models.py 存下的外部風險）＋ 預測 MVI，
     影像組內重複 5-fold × 20 配適 Cox（out-of-fold C-index）。
輸出：results/fusion/old_score_imaging.md
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "fusion"))
import old_score_models as OS  # noqa: E402

IF, M14 = OS.IF, OS.IF.M14
OUT = OS.OUT


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    meta = pd.read_csv(IF.SEG / "meta.csv", dtype={"patient": str})
    X, Y = np.load(IF.SEG / "images.npy"), np.load(IF.SEG / "masks.npy")
    masks = {k: v for k, v in IF.mask_sources(meta, X, Y).items() if k in ("v3", "ref")}
    f, _ = IF.patient_features(meta, X, masks)
    q = OS.imaging_cohort()
    d = M14.load_clinical().merge(f, on="pid").merge(q[["pid", "old_score", "milan_in"]], on="pid")
    d = d[d.mvi.notna()].reset_index(drop=True)
    y = d.mvi.values.astype(int)
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=IF.N_REP, random_state=IF.SEED).split(d, y))
    v3 = [f"v3:{k}" for k in IF.IMG]
    ref = [f"ref:{k}" for k in IF.SHAPE]
    designs = {"臨床": IF.CLIN, "Old score 單獨": ["old_score"], "臨床＋Old score": IF.CLIN + ["old_score"],
               "臨床＋v3 影像": IF.CLIN + v3, "臨床＋Old score＋v3 影像": IF.CLIN + ["old_score"] + v3,
               "臨床＋Old score＋現有標註邊緣形狀（參考上限）": IF.CLIN + ["old_score"] + ref}
    res, probs = [], {}
    for name, cols in designs.items():
        aucs, p = IF.cv_mvi(d[cols].values, y, splits, lambda: M14.clf())
        probs[name] = p
        res.append((name, np.mean(aucs), np.std(aucs, ddof=1)))
        print(f"MVI {name}: {np.mean(aucs):.3f}", flush=True)
    md = ["# 影像組：Old score × v3 影像\n", f"有病理 MVI 的病人 {len(d)} 人（MVI 陽性 {int(y.sum())}）。\n",
          "## 術前預測病理 MVI（重複分層 5-fold × 20）\n",
          "每次重複各算一次 AUC 取平均；「平均預測 AUC」是 20 次重複的預測先平均再算，差值和 CI 都用這一欄。\n",
          "| 模型 | AUC（每次重複平均 ± SD） | 平均預測 AUC | 與只用臨床的差（95% CI） |", "|---|---|---|---|"]
    for name, a, s in res:
        ci = "—" if name == "臨床" else "{:+.3f}（{:+.3f} 至 {:+.3f}）".format(
            roc_auc_score(y, probs[name]) - roc_auc_score(y, probs["臨床"]), *M14.boot_diff(y, probs[name], probs["臨床"]))
        md.append(f"| {name} | {a:.3f} ± {s:.3f} | {roc_auc_score(y, probs[name]):.3f} | {ci} |")

    # NTR：外部臨床風險 ＋ 預測 MVI
    risks = pd.read_csv(OUT / "old_score_imaging_risks.csv")
    base_col = "NTR|全部切除|1"
    s = d[["pid", "t", "ntr", "mvi", "milan_in"]].merge(risks[["pid", base_col]], on="pid")
    s["pMVI"] = probs["臨床＋Old score＋v3 影像"]
    s = s[s.t.notna() & (s.t > 0)].rename(columns={"t": "T", "ntr": "E", base_col: "_r"}).reset_index(drop=True)
    md += ["\n## 預測 NTR：大族群臨床集成（含 Old score）＋ 預測 MVI（影像組內 5-fold × 20）\n",
           "| 族群 | n | NTR | 只用外部風險（不需配適） | 外部風險（Cox 重配） | ＋預測 MVI（臨床＋分數＋v3） | ＋病理 MVI（術後才知道，上限） |",
           "|---|---|---|---|---|---|---|"]
    for lab, sub in [("影像組全部", s), ("其中 Milan 內", s[s.milan_in.astype(bool)].reset_index(drop=True))]:
        sub = sub.copy()
        for c in ("_r", "pMVI"):
            sub[c] = IF.zscore(sub[c])
        ext = concordance_index(sub["T"], -sub["_r"], sub["E"])
        c0 = IF.nested_cox_c(sub, ["_r"])[0]
        c1 = IF.nested_cox_c(sub, ["_r", "pMVI"])[0]
        c2 = IF.nested_cox_c(sub, ["_r", "mvi"])[0]
        md.append(f"| {lab} | {len(sub)} | {int(sub.E.sum())} | {ext:.3f} | {c0:.3f} | {c1:.3f}（{c1 - c0:+.3f}） | {c2:.3f}（{c2 - c0:+.3f}） |")
    (OUT / "old_score_imaging.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
