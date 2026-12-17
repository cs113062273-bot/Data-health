"""Stage E: add-ons on top of the senior's revised pipeline (analysis/24-26 of hcc-lr-vs-lt, commit f4cc941).

Run AFTER 24_clean_v2.py, 25_model_v2.py (needs risk_v2_lr.csv) from the hcc-lr-vs-lt folder.
  1. Same cohort, same folds as 25: penalised-Cox (my model) vs his 4-variable competing-risk Cox / 14-variable Cox.
  2. Sensitivity of resection-vs-transplant to patients with another cancer (HCC + something else).
  3. Tier cuts chosen with my model score instead of his 4-variable risk (min 100 per tier, same statistic).
Usage: merge_v2.py <path to hcc-lr-vs-lt folder>
"""
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.util import Surv

warnings.filterwarnings("ignore")
HLT = Path(sys.argv[1]).resolve()
OUT = Path(__file__).resolve().parents[2] / "results" / "best"
SEED = 42


def load(name, file):
    s = importlib.util.spec_from_file_location(name, HLT / "analysis" / file)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


G = load("g26", "26_groups_v2.py")
V, P2, L = G.V, G.P2, G.L
md = ["# 補充分析：學長修訂版框架下的檢查（2026-12-17）\n"]


def out(*x):
    for t in x:
        print(t)
        md.append(t)


def coxnet_lp(tr, te, feats, alpha=0.02, l1=0.3):
    imp = SimpleImputer(strategy="median").fit(tr[feats])
    sc = StandardScaler().fit(imp.transform(tr[feats]))
    y = Surv.from_arrays((tr.ntr_event == 1).values, tr.ntr_time.values)
    m = CoxnetSurvivalAnalysis(l1_ratio=l1, alphas=[alpha], fit_baseline_model=False, max_iter=100000)
    m.fit(sc.transform(imp.transform(tr[feats])), y)
    return m.predict(sc.transform(imp.transform(te[feats])))


def boot_ci(d, a, b, n=1000):
    rng, v = np.random.default_rng(SEED), []
    for _ in range(n):
        i = rng.integers(0, len(d), len(d))
        v.append(V.cidx(d.iloc[i], a[i]) - V.cidx(d.iloc[i], b[i]))
    return np.percentile(v, [2.5, 97.5])


def part1(c, oof4):
    out("## 1. 我的懲罰 Cox 模型 vs 學長的 4 變項 Cox（同一批病人、同一組交叉驗證分折）\n")
    feats = V.FT + ["log_sum"]
    c = c.assign(log_sum=np.log1p(c.sum_size_cm))
    inm = (c.milan_in == 1).values
    folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(c, c.ntr_event + 10 * inm))
    mine = np.zeros(len(c))
    mine_ft = np.zeros(len(c))
    for tr, te in folds:
        mine[te] += coxnet_lp(c.iloc[tr], c.iloc[te], feats) / 3
        mine_ft[te] += coxnet_lp(c.iloc[tr], c.iloc[te], V.FT) / 3
    out("| 族群 | 模型 | OOF C | 和 4 變項的差（95% CI） |", "|---|---|---|---|")
    res = {}
    for lab, mk in (("Milan 內", inm), ("全部切除", np.ones(len(c), bool))):
        d = c[mk].reset_index(drop=True)
        for nm, r in (("4 變項 Cox（學長）", oof4), ("懲罰 Cox，14 變項（移植組也能算）", mine_ft),
                      ("懲罰 Cox，14 變項＋腫瘤徑加總", mine)):
            r = r[mk]
            if nm.startswith("4"):
                out(f"| {lab} | {nm} | {V.cidx(d, r):.3f} | — |")
            else:
                lo, hi = boot_ci(d, r, oof4[mk])
                out(f"| {lab} | {nm} | {V.cidx(d, r):.3f} | {V.cidx(d, r) - V.cidx(d, oof4[mk]):+.3f}（{lo:+.3f} 至 {hi:+.3f}） |")
    # temporal: X (2000-2012) -> Y (2013-2018)
    tr, te = c[c.source == "X"], c[c.source == "Y"].reset_index(drop=True)
    ry4 = V.cif60(c[c.source == "X"], te, G.F4)
    rm = coxnet_lp(tr, te, feats)
    rf = coxnet_lp(tr, te, V.FT)
    out("\n時間外（2000–2012 訓練 → 2013–2018 測試）：\n", "| 族群 | 模型 | C | 5 年 AUC |", "|---|---|---|---|")
    for lab, mk in (("Milan 內", (te.milan_in == 1).values), ("全部切除", np.ones(len(te), bool))):
        dd = te[mk].reset_index(drop=True)
        for nm, r in (("4 變項 Cox（學長）", ry4), ("懲罰 Cox，14 變項", rf), ("懲罰 Cox，14 變項＋徑加總", rm)):
            out(f"| {lab} | {nm} | {V.cidx(dd, r[mk]):.3f} | {V.auc60(tr, dd, r[mk]):.3f} |")
    out("")
    return mine_ft, mine


def part2(d):
    out("## 2. 排除「HCC 之外還有其他癌症」的移植病人\n")
    raw = pd.read_excel(HLT / "HCC_transplant_deidentified.xlsx")
    raw.columns = [str(x).strip() for x in raw.columns]
    other = raw["cancer type"].astype(str).str.contains(",") | (raw["malignancy"] > 1)
    lt = pd.read_csv(HLT / "data_clean" / "lt_clean_v2.csv")
    lt["other_cancer"] = lt.lt_no.map(pd.Series(other.values, index=raw["No."].values)).fillna(False).astype(int)
    f = lt[(lt.salvage_lt == 0) & lt.os_month.notna() & lt.death.notna() & lt.milan_in.notna()].reset_index(drop=True)
    f = f[f.op_year.notna()].reset_index(drop=True)
    dl = d[d.trt == 1].reset_index(drop=True)
    assert len(f) == len(dl) and np.allclose(f.op_year, dl.op_year), "LT rows do not align"
    d = d.copy()
    d["other_cancer"] = 0
    d.loc[d.trt == 1, "other_cancer"] = f.other_cancer.values
    m = G.pick(d)
    n_oc = int(((m.trt == 1) & (m.other_cancer == 1)).sum())
    out(f"主分析族群的移植病人 {int((m.trt == 1).sum())} 人，其中另有其他癌症 {n_oc} 人。切除組沒有癌別欄位，無法同樣處理。\n")
    hi = lambda x: np.digitize(x.risk, CUTS) == 2  # noqa: E731
    out(*G.HEAD)
    for lab, x in (("主分析（含其他癌症者）", m), ("排除其他癌症的移植病人", m[(m.trt == 0) | (m.other_cancer == 0)])):
        x = x.reset_index(drop=True)
        for k, v in G.compare(x, {"全部": np.ones(len(x), bool), "高風險": hi(x)}, 1000).items():
            out(G.row(f"{lab}：{k}", v))
    out("")
    return d


def part3(c, mine_ft, d):
    out("## 3. 用我的模型分數分層（每組至少 100 人，Milan 內），和學長 4 變項分層比較\n")
    cm = c.assign(risk=mine_ft)
    mm = cm[cm.milan_in == 1]
    cuts = G.best_cuts(mm.risk.values, mm, 3, 100)
    out(f"| 分層依據 | 組別 | 人數 | 5 年 NTR | 5 年存活 | 10 年存活 |", "|---|---|---|---|---|---|")
    for nm, dd, cs in (("學長 4 變項", c.assign(risk=ORIG_OOF)[c.milan_in == 1], CUTS), ("我的模型", mm, cuts)):
        g = np.digitize(dd.risk, cs)
        for i, lab in enumerate(["低", "中", "高"]):
            s = dd[g == i]
            out(f"| {nm} | {lab} | {len(s)} | {P2.aj(s, 60):.0%} | {G.stat_os(s):.0%} | {G.stat_os(s, 120):.0%} |")
    # LR-vs-LT with my cuts: out-of-fold score for resection patients in c, full-fit score for everybody else
    lr = P2.prep(pd.read_csv(HLT / "data_clean" / "lr_clean_v2.csv"))
    lr = lr[(lr.dup == 0) & lr.os_month.notna() & lr.death.notna() & lr.milan_in.notna()].reset_index(drop=True)
    lt = pd.read_csv(HLT / "data_clean" / "lt_clean_v2.csv")
    lt["cp_ge6"] = (lt.child_pugh >= 6).astype(float).where(lt.child_pugh.notna())
    lt["multi_tumor"] = (lt.n_tumor >= 2).astype(float).where(lt.n_tumor.notna())
    lt = lt[(lt.salvage_lt == 0) & lt.os_month.notna() & lt.death.notna() & lt.milan_in.notna()].reset_index(drop=True)
    lr, lt = lr[lr.op_year.notna()].reset_index(drop=True), lt[lt.op_year.notna()].reset_index(drop=True)
    assert (d.trt == 0).sum() == len(lr) and (d.trt == 1).sum() == len(lt)
    dummy = dict(ntr_event=0, ntr_time=1)
    full_lr = pd.Series(coxnet_lp(c, lr.assign(**dummy), V.FT), index=lr.index)
    oof = lr.lr_row.map(pd.Series(mine_ft, index=c.lr_row))
    d2 = d.copy()
    d2["risk"] = np.nan
    d2.loc[d2.trt == 0, "risk"] = oof.fillna(full_lr).values
    d2.loc[d2.trt == 1, "risk"] = coxnet_lp(c, lt.assign(**dummy), V.FT)
    x = G.pick(d2).reset_index(drop=True)
    g = np.digitize(x.risk, cuts)
    out("\n切除 vs 移植（主分析族群，用我的分層切點）：\n", *G.HEAD)
    for k, v in G.compare(x, {"全部": np.ones(len(x), bool), "低風險": g == 0, "中風險": g == 1, "高風險": g == 2}, 1000).items():
        out(G.row(k, v))
    out("")


if __name__ == "__main__":
    c = V.cohort()
    ORIG_OOF = pd.read_csv(HLT / "data_clean" / "risk_v2_lr.csv").set_index("lr_row")["oof|4 變項 Cox｜全部"].reindex(c.lr_row).values
    m4 = c.assign(risk=ORIG_OOF)[c.milan_in == 1]
    CUTS = G.best_cuts(m4.risk.values, m4, 3, 100)
    mine_ft, mine = part1(c, ORIG_OOF)
    d = G.risks(c, ORIG_OOF)
    d = part2(d)
    part3(c, mine_ft, d)
    (OUT / "補充分析_v2框架.md").write_text("\n".join(md) + "\n", encoding="utf-8")
