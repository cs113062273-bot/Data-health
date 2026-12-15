"""醫師版機率表：各分組切除後 NTR、任何復發、存活的機率，以及切除 vs 移植的存活機率。

切除：學長 lr_clean，去重複，全年代。
  NTR：第一次復發超出 Milan（ntr_event = 1），其他事件（Milan 內復發、無復發死亡）當競爭風險，Aalen–Johansen。
  任何復發：無復發死亡當競爭風險，Aalen–Johansen。
  存活：Kaplan–Meier。
切除 vs 移植：2005–2018、排除補救性移植、overlap 加權（學長 06 的傾向分數變項），加權 KM。
輸出：results/fusion/old_score_probs.md
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import AalenJohansenFitter, KaplanMeierFitter

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import old_score_models as OS  # noqa: E402

M06 = OS.M06


def cif(t, ev, code, at) -> float:
    if (ev == code).sum() == 0:
        return 0.0
    a = AalenJohansenFitter(calculate_variance=False).fit(t, ev, event_of_interest=code)
    s = a.cumulative_density_
    return float(s[s.index <= at].iloc[-1, 0]) if (s.index <= at).any() else 0.0


def km(t, e, at, w=None) -> float:
    return float(KaplanMeierFitter().fit(t, e, weights=w).survival_function_at_times(at).iloc[0])


def pct(x) -> str:
    return "—" if x is None or np.isnan(x) else f"{100 * x:.0f}%"


def lr_frames(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = d[~d.dup & (d.time_bad == 0)]
    ntr = base[(base.event_type_unknown == 0) & base.ntr_event.notna() & base.ntr_time.notna()].copy()
    ntr["T"], ntr["E"] = ntr.ntr_time.clip(lower=0.1), ntr.ntr_event.astype(int).clip(upper=2)
    ntr.loc[ntr.ntr_event >= 2, "E"] = 2
    rec = base[base.recur.notna() & base.dfs_month.notna()].copy()
    rec["T"] = rec.dfs_month.clip(lower=0.1)
    rec["E"] = np.select([rec.recur == 1, rec.death == 1], [1, 2], default=0)
    surv = d[~d.dup & d.os_month.notna() & d.death.notna()].copy()
    surv["T"], surv["E"] = surv.os_month.clip(lower=0.1), surv.death.astype(int)
    return ntr, rec, surv


def row(lab: str, mask_fn, ntr, rec, surv) -> str:
    a, b, c = ntr[mask_fn(ntr)], rec[mask_fn(rec)], surv[mask_fn(surv)]
    if len(c) < 10:
        return f"| {lab} | {len(c)} | 人數太少 | | | | |"
    return (f"| {lab} | {len(c)} | {pct(cif(a['T'], a['E'], 1, 36))} | {pct(cif(a['T'], a['E'], 1, 60))} "
            f"| {pct(cif(b['T'], b['E'], 1, 60))} | {pct(km(c['T'], c['E'], 60))} | {pct(km(c['T'], c['E'], 120))} |")


HEAD = ["| 分組 | 人數 | 3 年 NTR | 5 年 NTR | 5 年任何復發 | 5 年存活 | 10 年存活 |", "|---|---|---|---|---|---|---|"]


def lr_tables(d: pd.DataFrame) -> list[str]:
    md = []
    for title, sub in [("全部切除病人", d), ("術前 Milan 內的切除病人", d[d.milan_in == 1])]:
        ntr, rec, surv = lr_frames(sub)
        md += [f"\n### {title}\n", "**依 Old score**\n"] + HEAD
        groups = [("0 分", lambda x: x.old_score == 0), ("2–3 分", lambda x: x.old_score.between(2, 3)),
                  ("4–5 分", lambda x: x.old_score.between(4, 5)), ("≥ 6 分", lambda x: x.old_score >= 6),
                  ("**< 4 分**", lambda x: x.old_score < 4), ("**≥ 4 分**", lambda x: x.old_score >= 4),
                  ("全部", lambda x: x.old_score.notna())]
        md += [row(lab, f, ntr, rec, surv) for lab, f in groups]
        md += ["\n**依單一因子（有 / 沒有）**\n"] + HEAD
        factors = [("最大腫瘤 > 4.5 cm", lambda x: x.max_size_cm > 4.5, lambda x: x.max_size_cm <= 4.5),
                   ("AFP > 100", lambda x: x.afp > 100, lambda x: x.afp <= 100),
                   ("NLR > 2.5", lambda x: x.nlr > 2.5, lambda x: x.nlr <= 2.5),
                   ("多顆腫瘤", lambda x: x.n_tumor >= 2, lambda x: x.n_tumor == 1),
                   ("白蛋白 < 3.5", lambda x: x.albumin < 3.5, lambda x: x.albumin >= 3.5)]
        if title == "全部切除病人":
            factors.append(("超出 Milan", lambda x: x.milan_in == 0, lambda x: x.milan_in == 1))
        for lab, yes, no in factors:
            md.append(row(f"{lab}：有", yes, ntr, rec, surv))
            md.append(row(f"{lab}：沒有", no, ntr, rec, surv))
    return md


def lrlt_tables(d: pd.DataFrame) -> list[str]:
    md = []
    for title, mo in [("不限 Milan", False), ("術前 Milan 內", True)]:
        x = OS.lrlt_frame(d, milan_only=mo)
        w, _ = M06.overlap_weights(x)
        md += [f"\n### {title}\n",
               "| Old score | 切除 n | 移植 n | 切除 5 年存活 | 移植 5 年存活 | 差 | 切除 10 年存活 | 移植 10 年存活 | 差 |",
               "|---|---|---|---|---|---|---|---|---|"]
        for lab, g in [("< 4 分", 0), ("≥ 4 分", 1)]:
            m = (x.hi == g).values
            r, t = m & (x.trt == 0).values, m & (x.trt == 1).values
            v = {(a, at): km(x.os_month.values[s], x.death.values[s], at, w[s]) for a, s in (("r", r), ("t", t)) for at in (60, 120)}
            md.append(f"| {lab} | {r.sum()} | {t.sum()} | {pct(v['r', 60])} | {pct(v['t', 60])} | {100 * (v['t', 60] - v['r', 60]):+.0f} "
                      f"| {pct(v['r', 120])} | {pct(v['t', 120])} | {100 * (v['t', 120] - v['r', 120]):+.0f} |")
    return md


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    d = OS.lr_all()
    md = ["# 醫師版機率表（Old score 與各因子）\n",
          "切除病人：去重複後全部年代。NTR = 第一次復發就超出 Milan（無法再移植的復發）；Milan 內復發和無復發死亡當競爭風險。",
          "機率是實際觀察到的累積發生率（Aalen–Johansen）或存活率（Kaplan–Meier），不是模型外推。",
          "Old score 用反推規則計算：最大腫瘤 > 4.5 cm 3 分；AFP > 100、NLR > 2.5、多顆、白蛋白 < 3.5 各 2 分。\n",
          "## 一、切除後會怎樣"]
    md += lr_tables(d)
    md += ["\n## 二、同樣條件的人，切除 vs 移植的存活機率\n",
           "2005–2018 年手術，排除補救性移植，overlap 加權讓兩組的年齡、性別、病毒、AFP、ALBI、血小板、Child-Pugh、顆數、大小、年代可比。",
           "移植人數少，這些差的信賴區間都很寬（見 old_score.md D 節）。"]
    md += lrlt_tables(d)
    out = OS.OUT / "old_score_probs.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
