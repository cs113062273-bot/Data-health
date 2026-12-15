"""把李醫師的 Old score（0–10 分，原切點 4）對回學長清理後的切除、移植病人。

Old_score_matched.xlsx 每列一位病人：
  切除：Resection Case no ＋ OP date；同一人兩次手術時以「; 」分隔，兩次都給同一分數。
  移植：Transplantation Cases No.（對 lt_clean.lt_no）。
切除的 case no 在來源 X、Y 會重複，所以用手術日期配對：學長的 op_year 由「最後追蹤日 − OS 月數」
回推，誤差約一個月，取 |差| ≤ 0.25 年中最接近的一筆。

輸出：results/fusion/old_score_lr.csv（lr_row, score）、old_score_lt.csv（lt_no, score）
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SENIOR = ROOT / "hcc-lr-vs-lt"
OUT = ROOT / "results" / "fusion"
TOL = 0.25


def frac_year(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s, errors="coerce")
    return d.dt.year + (d.dt.dayofyear - 1) / 365.25


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    raw = pd.read_excel(ROOT / "Old_score_matched.xlsx")
    raw.columns = ["rc", "rrow", "tc", "trow", "opd", "score"]
    raw["pid_old"] = np.arange(len(raw))

    # 切除：展開「; 」
    r = raw[raw.rc.notna()].copy()
    r["rc"] = r.rc.astype(str).str.split(";")
    r["opd"] = r.opd.astype(str).str.split(";")
    r = r.explode(["rc", "opd"])
    r["rc"] = pd.to_numeric(r.rc.str.strip(), errors="coerce")
    r["opy"] = frac_year(r.opd.str.strip())
    lr = pd.read_csv(SENIOR / "data_clean" / "lr_clean.csv")
    lr["lr_row"] = lr.index
    m = r.merge(lr[["lr_row", "case_no", "op_year", "source"]], left_on="rc", right_on="case_no", how="left")
    m["gap"] = (m.op_year - m.opy).abs()
    m = m[m.gap <= TOL].sort_values("gap").drop_duplicates(["pid_old", "rc", "opd"])
    taken = m.drop_duplicates("lr_row")
    print(f"切除：分數表 {len(r)} 筆手術，配到 {taken.lr_row.nunique()} 列"
          f"（來源 {taken.source.value_counts().to_dict()}；日期差中位 {taken.gap.median() * 365:.0f} 天）")
    unm = r[~r.set_index(['pid_old', 'rc']).index.isin(m.set_index(['pid_old', 'rc']).index)]
    print(f"  沒配到 {len(unm)} 筆")

    lt = pd.read_csv(SENIOR / "data_clean" / "lt_clean.csv")
    t = raw[raw.tc.notna()][["tc", "score", "pid_old"]].rename(columns={"tc": "lt_no"})
    t["lt_no"] = t.lt_no.astype(int)
    tm = t.merge(lt[["lt_no"]], on="lt_no")
    print(f"移植：分數表 {len(t)} 人，配到 lt_clean {len(tm)} / {len(lt)} 人")

    OUT.mkdir(parents=True, exist_ok=True)
    taken[["lr_row", "score", "pid_old"]].to_csv(OUT / "old_score_lr.csv", index=False)
    tm.to_csv(OUT / "old_score_lt.csv", index=False)


if __name__ == "__main__":
    main()
