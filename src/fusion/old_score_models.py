"""李醫師 Old score 的融合分析。

Old score（0–10，原切點 4）用反推的規則重算給每位病人（old_score_match.py 對回的實際分數用來檢驗規則）：
  最大腫瘤 > 4.5 cm 3 分；AFP > 100、NLR > 2.5、多顆腫瘤、白蛋白 < 3.5 各 2 分；缺值當 0 分。

分析：
  A. 規則和實際分數的一致性；實際分數 vs 重算分數的預後力（同一批病人）
  B. P2 NTR、P1 復發：學長的模型（Cox／RSF／GB／集成）加上 Old score，CV 5-fold×3 與時間外驗證（X→Y）
  C. 影像組外部驗證（完全沒參與訓練）：NTR 與任何復發，bootstrap 差異 CI
  D. 切除 vs 移植：Old score ≥ 4 是否標出「移植較好」的病人（overlap 加權，交互作用，policy value）
  E. P3 替代：Old score 對移植後死亡的 C-index

輸出：results/fusion/old_score.md
"""
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.util import Surv

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
SENIOR = ROOT / "hcc-lr-vs-lt"
OUT = ROOT / "results" / "fusion"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SENIOR / "analysis"))
SEED = 42
N_BOOT = 1000


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


M05 = load_module("p2", SENIOR / "analysis" / "05_p2_competing.py")
M06 = load_module("lrlt", SENIOR / "analysis" / "06_lr_vs_lt.py")
M08 = load_module("p1", SENIOR / "analysis" / "08_p1_recurrence.py")
M21 = load_module("headroom", SENIOR / "analysis" / "21_model_headroom.py")
IF = load_module("imaging_fusion", ROOT / "src" / "fusion" / "imaging_fusion.py")

BASE, PLUS = M21.BASE, M21.PLUS


def old_score(size, afp, nlr, n_tumor, albumin) -> pd.Series:
    pts = lambda cond: cond.fillna(False).astype(int)  # noqa: E731
    return (3 * pts(size > 4.5) + 2 * pts(afp > 100) + 2 * pts(nlr > 2.5)
            + 2 * pts(n_tumor >= 2) + 2 * pts(albumin < 3.5)).astype(float)


def models(extra: list[str]) -> dict:
    imp = lambda: SimpleImputer(strategy="median")  # noqa: E731
    return {
        "Cox": (BASE + extra, lambda: make_pipeline(imp(), StandardScaler(), CoxPHSurvivalAnalysis(alpha=100))),
        "RSF": (PLUS + extra, lambda: make_pipeline(imp(), RandomSurvivalForest(
            n_estimators=500, min_samples_leaf=15, max_features="sqrt", n_jobs=-1, random_state=SEED))),
        "GB": (PLUS + extra, lambda: make_pipeline(imp(), GradientBoostingSurvivalAnalysis(
            n_estimators=300, learning_rate=0.05, max_depth=2, subsample=0.8, random_state=SEED))),
    }


def fit_predict(tr: pd.DataFrame, te: pd.DataFrame, tcol: str, ecol: str, extra: list[str]) -> dict:
    y = Surv.from_arrays(event=(tr[ecol] == 1).values, time=tr[tcol].values)
    p = {k: make().fit(tr[f], y).predict(te[f]) for k, (f, make) in models(extra).items()}
    p["集成"] = np.mean([rankdata(v) / len(te) for v in p.values()], axis=0)
    return p


def score_fold(y_tr, te, tcol, ecol, risk) -> tuple:
    t, e = te[tcol].values, (te[ecol] == 1).values
    c = concordance_index_censored(e, t, risk)[0]
    try:
        auc = cumulative_dynamic_auc(y_tr, Surv.from_arrays(event=e, time=t), risk, np.array([60]))[0][0]
    except ValueError:
        auc = np.nan
    return c, auc


# ---------------- 資料 ----------------
def lr_all() -> pd.DataFrame:
    from data import load_surgery
    flags = load_surgery()[["duplicate", "in_imaging"]].reset_index(drop=True)
    d = pd.read_csv(SENIOR / "data_clean" / "lr_clean.csv")
    d["lr_row"] = d.index
    d["dup"] = flags.duplicate.values
    d["in_img"] = flags.in_imaging.values
    d = M21.add_features(M05.prep(d))
    d["old_score"] = old_score(d.max_size_cm, d.afp, d.nlr, d.n_tumor, d.albumin)
    act = pd.read_csv(OUT / "old_score_lr.csv")
    d = d.merge(act[["lr_row", "score"]].rename(columns={"score": "old_actual"}), on="lr_row", how="left")
    return d


def p2_cohort(d: pd.DataFrame, milan_only: bool = True) -> pd.DataFrame:
    c = d[(d.event_type_unknown == 0) & (d.time_bad == 0) & d.ntr_event.notna() & ~d.dup & ~d.in_img].copy()
    if milan_only:
        c = c[c.milan_in == 1]
    c["ntr_event"] = c.ntr_event.astype(int)
    c["ntr_time"] = c.ntr_time.clip(lower=0.1)
    return c.reset_index(drop=True)


def p1_cohort(d: pd.DataFrame, milan_only: bool = True) -> pd.DataFrame:
    c = d[(d.time_bad == 0) & d.recur.notna() & ~d.dup & ~d.in_img].copy()
    if milan_only:
        c = c[c.milan_in == 1]
    c["ev"] = np.select([c.recur == 1, c.death == 1], [1, 2], default=0)
    c["t"] = c.dfs_month.clip(lower=0.1)
    return c.reset_index(drop=True)


def imaging_cohort() -> pd.DataFrame:
    q = IF.imaging_clinical()
    raw = pd.read_excel(SENIOR / "影像病人臨床資料 去辨識化.xlsx")
    num = lambda s: pd.to_numeric(s.astype(str).str.replace(",", "").str.replace("<", "").str.strip(), errors="coerce")  # noqa: E731
    x = pd.DataFrame({"pid": raw["收案號"], "afp": num(raw["PreopAFP"]), "albumin": raw["Alb"],
                      "n_tumor": raw["PreOP_number"], "recur_code": raw["DFS_code"]}).groupby("pid", as_index=False).first()
    q = q.merge(x, on="pid")
    q["old_score"] = old_score(q.max_size_cm, q.afp, q.nlr, q.n_tumor, q.albumin)
    for k in PLUS:  # 影像組沒有的衍生欄位補缺值，交給 pipeline 的中位數補值
        if k not in q:
            q[k] = np.nan
    o = load_module("m14", SENIOR / "analysis" / "14_mvi_pilot.py").load_clinical()[["pid", "t", "ntr", "mvi"]]
    q = q.merge(o, on="pid")
    q["recur"] = (q.recur_code == 1).astype(int)
    return q[q.t.notna() & (q.t > 0)].reset_index(drop=True)


# ---------------- A ----------------
def part_a(d: pd.DataFrame) -> list[str]:
    m = d[d.old_actual.notna()]
    exact = (m.old_actual == m.old_score).mean()
    near = ((m.old_actual - m.old_score).abs() <= 1).mean()
    r = np.corrcoef(m.old_actual, m.old_score)[0, 1]
    agree4 = ((m.old_actual >= 4) == (m.old_score >= 4)).mean()
    md = ["## A. Old score 的規則\n",
          f"對回的切除病人 {len(m)} 列。反推規則和醫師實際分數：完全相同 {exact:.1%}、差 ≤ 1 分 {near:.1%}、"
          f"相關 r = {r:.2f}；以 4 分切點分高低，一致 {agree4:.1%}。\n",
          "規則：最大腫瘤 > 4.5 cm 3 分；AFP > 100 ng/mL、NLR > 2.5、多顆腫瘤、白蛋白 < 3.5 g/dL 各 2 分。\n",
          "同一批病人（去重複）上，實際分數和重算分數單獨預測結局的 C-index：\n",
          "| 結局 | 族群 | n | 事件 | 實際分數 | 重算分數 |", "|---|---|---|---|---|---|"]
    for lab, coh, tcol, ecol in [("NTR", p2_cohort, "ntr_time", "ntr_event"), ("任何復發", p1_cohort, "t", "ev")]:
        for sub, milan in [("Milan 內", True), ("全部切除", False)]:
            c = coh(d, milan)
            c = c[c.old_actual.notna()]
            e = c[ecol] == 1
            md.append(f"| {lab} | {sub} | {len(c)} | {int(e.sum())} | {concordance_index(c[tcol], -c.old_actual, e):.3f} | "
                      f"{concordance_index(c[tcol], -c.old_score, e):.3f} |")
    return md + [""]


# ---------------- B ----------------
def part_b(d: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    md = ["## B. 大族群：加入 Old score（去重複、排除影像組）\n",
          "CV：重複分層 5-fold × 3；時間外：來源 X（2000–2012）訓練 → 來源 Y（2013–2018）測試。\n",
          "| 任務 | 族群 | n | 事件 | 模型 | CV C（不含分數） | CV C（含分數） | 差 | 時間外 C（不含） | 時間外 C（含） | 差 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for task, coh, tcol, ecol in [("P2 NTR", p2_cohort, "ntr_time", "ntr_event"), ("P1 復發", p1_cohort, "t", "ev")]:
        for sub, milan in [("Milan 內", True), ("全部切除", False)]:
            c = coh(d, milan)
            splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(c, c[ecol]))
            cv = {(k, s): [] for k in ("Cox", "RSF", "GB", "集成") for s in (0, 1)}
            for tr, te in splits:
                dtr, dte = c.iloc[tr], c.iloc[te]
                y_tr = Surv.from_arrays(event=(dtr[ecol] == 1).values, time=dtr[tcol].values)
                for s, extra in ((0, []), (1, ["old_score"])):
                    for k, v in fit_predict(dtr, dte, tcol, ecol, extra).items():
                        cv[(k, s)].append(score_fold(y_tr, dte, tcol, ecol, v)[0])
            tr, te = c[c.source == "X"], c[c.source == "Y"]
            y_tr = Surv.from_arrays(event=(tr[ecol] == 1).values, time=tr[tcol].values)
            tv = {}
            for s, extra in ((0, []), (1, ["old_score"])):
                for k, v in fit_predict(tr, te, tcol, ecol, extra).items():
                    tv[(k, s)] = score_fold(y_tr, te, tcol, ecol, v)[0]
            for k in ("Cox", "RSF", "GB", "集成"):
                a, b = np.mean(cv[(k, 0)]), np.mean(cv[(k, 1)])
                rows.append({"task": task, "cohort": sub, "model": k, "cv0": a, "cv1": b, "tv0": tv[(k, 0)], "tv1": tv[(k, 1)]})
                md.append(f"| {task} | {sub} | {len(c)} | {int((c[ecol] == 1).sum())} | {k} | {a:.3f} | {b:.3f} | {b - a:+.3f} | "
                          f"{tv[(k, 0)]:.3f} | {tv[(k, 1)]:.3f} | {tv[(k, 1)] - tv[(k, 0)]:+.3f} |")
            print(f"B {task} {sub} done", flush=True)
    return md + [""], pd.DataFrame(rows)


# ---------------- C ----------------
def boot_diff(t, e, r1, r0, n=N_BOOT) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(t), len(t))
        if e[i].sum() < 2:
            continue
        out.append(concordance_index(t[i], -r1[i], e[i]) - concordance_index(t[i], -r0[i], e[i]))
    return tuple(np.percentile(out, [2.5, 97.5]))


def part_c(d: pd.DataFrame, q: pd.DataFrame) -> tuple[list[str], dict]:
    md = ["## C. 影像組外部驗證（2013–14 年，完全沒參與訓練）\n",
          "模型用大族群全部年代訓練（去重複、排除影像組本人）。差的 95% CI 來自 bootstrap。\n",
          "| 結局 | 訓練族群 | 測試族群 | n | 事件 | 只用 Old score | 集成（不含分數） | 集成（含分數） | 差（95% CI） |",
          "|---|---|---|---|---|---|---|---|---|"]
    keep = {}
    for task, coh, tcol, ecol, qe in [("NTR", p2_cohort, "ntr_time", "ntr_event", "ntr"), ("任何復發", p1_cohort, "t", "ev", "recur")]:
        for trn, milan in [("Milan 內切除", True), ("全部切除", False)]:
            c = coh(d, milan)
            p0 = fit_predict(c, q, tcol, ecol, [])["集成"]
            p1 = fit_predict(c, q, tcol, ecol, ["old_score"])["集成"]
            keep[(task, trn)] = (p0, p1)
            for sub, m in [("影像組全部", np.ones(len(q), bool)), ("其中 Milan 內", q.milan_in.values.astype(bool))]:
                t, e = q.t.values[m], q[qe].values[m].astype(bool)
                c0, c1 = concordance_index(t, -p0[m], e), concordance_index(t, -p1[m], e)
                cs = concordance_index(t, -q.old_score.values[m], e)
                lo, hi = boot_diff(t, e, p1[m], p0[m])
                md.append(f"| {task} | {trn} | {sub} | {m.sum()} | {e.sum()} | {cs:.3f} | {c0:.3f} | {c1:.3f} | "
                          f"{c1 - c0:+.3f}（{lo:+.3f} 至 {hi:+.3f}） |")
            print(f"C {task} {trn} done", flush=True)
    return md + [""], keep


# ---------------- D ----------------
def lrlt_frame(d: pd.DataFrame, milan_only: bool) -> pd.DataFrame:
    lr = d[~d.dup & d.os_month.notna() & d.death.notna() & d.op_year.notna()].copy()
    lr["trt"] = 0
    lt = pd.read_csv(SENIOR / "data_clean" / "lt_clean.csv")
    lt = lt[lt.salvage_lt == 0].copy()
    lt["trt"] = 1
    lt["old_score"] = old_score(lt.max_size_cm, lt.afp, lt.nlr, lt.n_tumor, lt.albumin).where(lt.max_size_cm.notna())
    act = pd.read_csv(OUT / "old_score_lt.csv")
    lt = lt.merge(act[["lt_no", "score"]].rename(columns={"score": "old_actual"}), on="lt_no", how="left")
    x = pd.concat([lr, lt], ignore_index=True)
    x["multi_tumor"] = (x.n_tumor >= 2).astype(float).where(x.n_tumor.notna())
    x["cp_ge6"] = (x.child_pugh >= 6).astype(float).where(x.child_pugh.notna())
    x["os_month"] = x.os_month.clip(lower=0.1)
    x = x[(x.op_year >= M06.ERA[0]) & (x.op_year < M06.ERA[1]) & x.old_score.notna()]
    if milan_only:
        x = x[x.milan_in == 1]
    x["hi"] = (x.old_score >= 4).astype(int)
    return x.reset_index(drop=True)


def wkm(t, e, w, at) -> float:
    k = KaplanMeierFitter().fit(t, e, weights=w)
    return float(k.survival_function_at_times(at).iloc[0])


def policy_values(x: pd.DataFrame, w: np.ndarray, at: float) -> dict:
    out = {}
    for g in (0, 1):
        for a in (0, 1):
            m = ((x.hi == g) & (x.trt == a)).values
            out[(g, a)] = wkm(x.os_month.values[m], x.death.values[m], w[m], at)
    pi1 = w[x.hi.values == 1].sum() / w.sum()
    v = {"全部切除": (1 - pi1) * out[(0, 0)] + pi1 * out[(1, 0)],
         "全部移植": (1 - pi1) * out[(0, 1)] + pi1 * out[(1, 1)],
         "≥4 分才移植": (1 - pi1) * out[(0, 0)] + pi1 * out[(1, 1)]}
    v["gain_lo"] = out[(0, 1)] - out[(0, 0)]
    v["gain_hi"] = out[(1, 1)] - out[(1, 0)]
    v["share_hi"] = pi1
    return v


def part_d(d: pd.DataFrame) -> list[str]:
    md = ["## D. 切除 vs 移植：Old score ≥ 4 能不能標出移植較好的人\n",
          "整體存活（OS），2005–2018 年手術、排除補救性移植、overlap 加權（學長 06 的傾向分數變項）。"
          "移植組的分數：有醫師實際分數的用實際分數算規則一致性，分析一律用重算分數（兩組同一定義）。"
          "CI 來自分組 bootstrap。\n"]
    rng = np.random.default_rng(SEED)
    for lab, milan in [("術前 Milan 內（學長主分析族群）", True), ("不限 Milan", False)]:
        x = lrlt_frame(d, milan)
        w, _ = M06.overlap_weights(x)
        n = {(g, a): int(((x.hi == g) & (x.trt == a)).sum()) for g in (0, 1) for a in (0, 1)}
        dd = {(g, a): int(x[(x.hi == g) & (x.trt == a)].death.sum()) for g in (0, 1) for a in (0, 1)}
        pv = {h: policy_values(x, w, h) for h in (60, 120)}
        boots = {h: [] for h in (60, 120)}
        for _ in range(300):
            idx = np.concatenate([rng.choice(np.where(x.trt == a)[0], (x.trt == a).sum()) for a in (0, 1)])
            b = x.iloc[idx].reset_index(drop=True)
            try:
                wb, _ = M06.overlap_weights(b)
                for h in (60, 120):
                    boots[h].append(policy_values(b, wb, h))
            except Exception:
                pass
        ci = lambda h, f: np.percentile([f(v) for v in boots[h]], [2.5, 97.5]) * 100  # noqa: E731
        df = pd.DataFrame({"T": x.os_month, "E": x.death, "lt": x.trt, "hi": x.hi, "w": w})
        df["lt_x_hi"] = df["lt"] * df["hi"]
        s = CoxPHFitter().fit(df, "T", "E", weights_col="w", robust=True).summary.loc["lt_x_hi"]
        md += [f"### {lab}\n",
               f"切除 {n[(0, 0)] + n[(1, 0)]} 人、移植 {n[(0, 1)] + n[(1, 1)]} 人；≥ 4 分佔加權族群 {pv[60]['share_hi']:.0%}。\n",
               "| 分組 | 切除 n / 死亡 | 移植 n / 死亡 | 移植效益 5 年（百分點，95% CI） | 移植效益 10 年 |", "|---|---|---|---|---|"]
        for g, key in [(0, "gain_lo"), (1, "gain_hi")]:
            a5, a10 = pv[60][key] * 100, pv[120][key] * 100
            l5, h5 = ci(60, lambda v, k=key: v[k])
            l10, h10 = ci(120, lambda v, k=key: v[k])
            md.append(f"| {'≥ 4 分' if g else '< 4 分'} | {n[(g, 0)]} / {dd[(g, 0)]} | {n[(g, 1)]} / {dd[(g, 1)]} | "
                      f"{a5:+.0f}（{l5:+.0f} 至 {h5:+.0f}） | {a10:+.0f}（{l10:+.0f} 至 {h10:+.0f}） |")
        md.append(f"\n治療 × 高分交互作用（加權 Cox，HR 比值）：{s['exp(coef)']:.2f}"
                  f"（{s['exp(coef) lower 95%']:.2f}–{s['exp(coef) upper 95%']:.2f}），p = {s['p']:.2f}。小於 1 表示高分者移植的相對好處較大。\n")
        md += ["| 策略 | 5 年平均 OS | 比全部切除（95% CI） | 10 年平均 OS | 比全部切除（95% CI） |", "|---|---|---|---|---|"]
        for k in ("全部切除", "全部移植", "≥4 分才移植"):
            cells = []
            for h in (60, 120):
                v = pv[h][k] * 100
                if k == "全部切除":
                    cells += [f"{v:.1f}%", "—"]
                else:
                    lo, hi = ci(h, lambda b, kk=k: b[kk] - b["全部切除"])
                    cells += [f"{v:.1f}%", f"{v - pv[h]['全部切除'] * 100:+.1f}（{lo:+.1f} 至 {hi:+.1f}）"]
            md.append(f"| {k} | " + " | ".join(cells) + " |")
        md.append("")
        print(f"D {lab} done", flush=True)
    return md


# ---------------- E ----------------
def part_e() -> list[str]:
    lt = pd.read_csv(SENIOR / "data_clean" / "lt_clean.csv")
    lt["old_score"] = old_score(lt.max_size_cm, lt.afp, lt.nlr, lt.n_tumor, lt.albumin).where(lt.max_size_cm.notna())
    act = pd.read_csv(OUT / "old_score_lt.csv")
    lt = lt.merge(act[["lt_no", "score"]].rename(columns={"score": "old_actual"}), on="lt_no", how="left")
    md = ["## E. P3 替代：移植後死亡（移植組沒有復發日期）\n",
          "| 分數 | n | 死亡 | C-index（95% CI） |", "|---|---|---|---|"]
    rng = np.random.default_rng(SEED)
    for lab, col in [("醫師實際分數", "old_actual"), ("重算分數", "old_score")]:
        x = lt[lt[col].notna() & lt.os_month.notna()]
        t, e, r = x.os_month.values, x.death.values.astype(bool), x[col].values
        c = concordance_index(t, -r, e)
        bs = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(x), len(x))
            if e[i].sum() >= 2:
                bs.append(concordance_index(t[i], -r[i], e[i]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        md.append(f"| {lab} | {len(x)} | {int(e.sum())} | {c:.3f}（{lo:.3f}–{hi:.3f}） |")
    return md + [""]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    d = lr_all()
    q = imaging_cohort()
    print(f"LR rows {len(d)}, imaging {len(q)} (NTR {q.ntr.sum()}, recur {q.recur.sum()})", flush=True)
    md = ["# Old score（李醫師）融合分析\n"]
    md += part_a(d)
    print("A done", flush=True)
    md += part_e()
    md += part_d(d)
    mc, keep = part_c(d, q)
    md += mc
    pd.DataFrame({"pid": q.pid, **{f"{k[0]}|{k[1]}|{s}": v[s] for k, v in keep.items() for s in (0, 1)}}).to_csv(
        OUT / "old_score_imaging_risks.csv", index=False, encoding="utf-8-sig")
    mb, rows = part_b(d)
    md += mb
    rows.to_csv(OUT / "old_score_cv.csv", index=False, encoding="utf-8-sig")
    (OUT / "old_score.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
