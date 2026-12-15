"""P2（不可移植復發，NTR）臨床模型：學長的 competing-risk 流程 ＋ Hao 的資料清理。

學長的族群（術前 Milan 內的切除病人，1,479 人）裡有 Hao 用「臨床數值指紋」找到的重複列，
以及和影像組是同一人的病人。這裡用學長 21_model_headroom.py 的同一組模型與切分，比較三種族群：
  原始              學長的族群
  去重複            移除重複列（保留第一筆）
  去重複＋排除影像組 再移除影像組病人，讓影像組可以當完全沒看過的外部測試
評估：重複分層 5-fold × 3（Harrell C、時間相依 AUC 24/60 月）與時間外驗證（來源 X → 來源 Y）。

輸出：results/fusion/p2_clinical_fusion.md、results/fusion/p2_clinical_cv.csv
"""
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
SENIOR = ROOT / "hcc-lr-vs-lt" / "analysis"
OUT = ROOT / "results" / "fusion"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SENIOR))


def load_module(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, SENIOR / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


M05 = load_module("p2", "05_p2_competing.py")
M21 = load_module("headroom", "21_model_headroom.py")


def cohort_with_flags() -> pd.DataFrame:
    from data import load_surgery
    flags = load_surgery()[["duplicate", "in_imaging"]].reset_index(drop=True)
    c = M21.add_features(M05.load_lr())
    c["dup"] = flags.duplicate.values[c.lr_row.values]
    c["in_img"] = flags.in_imaging.values[c.lr_row.values]
    return c


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    c = cohort_with_flags()
    variants = {"原始（學長）": c, "去重複": c[~c.dup], "去重複＋排除影像組": c[~c.dup & ~c.in_img]}
    md = ["# P2 臨床模型：學長流程 ＋ Hao 去重複\n",
          f"學長族群 {len(c)} 人，其中重複列 {int(c.dup.sum())}、和影像組同一人 {int(c.in_img.sum())}。\n",
          "| 族群 | n | NTR | 模型 | CV C | CV AUC 24 | CV AUC 60 | 時間外 C | 時間外 AUC 60 |",
          "|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for vname, v in variants.items():
        v = v.reset_index(drop=True)
        splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=M21.SEED).split(v, v.ntr_event))
        cv, temporal = M21.run(v, "ntr_time", "ntr_event", splits)
        for m, g in cv.groupby("model", sort=False):
            t = temporal[m]
            rows.append({"cohort": vname, "model": m, "n": len(v), "ntr": int((v.ntr_event == 1).sum()),
                         "cv_c": g.c.mean(), "cv_c_sd": g.c.std(), "cv_auc24": g.auc24.mean(), "cv_auc60": g.auc60.mean(),
                         "tv_c": t[0], "tv_auc60": t[2]})
            md.append(f"| {vname} | {len(v)} | {int((v.ntr_event == 1).sum())} | {m} | {g.c.mean():.3f} ± {g.c.std():.3f} | "
                      f"{g.auc24.mean():.3f} | {g.auc60.mean():.3f} | {t[0]:.3f} | {t[2]:.3f} |")
        print(f"{vname} done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "p2_clinical_cv.csv", index=False, encoding="utf-8-sig")
    (OUT / "p2_clinical_fusion.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
