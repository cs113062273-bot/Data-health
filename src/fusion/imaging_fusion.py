"""影像組融合：學長的 MVI 中介流程 × Hao 的 v3 分割 × 大族群臨床 NTR 風險。

步驟
  1. 腫瘤範圍三種來源（512 空間，皆為沒看過該病人的預測）：
       v3   Hao v3 集成（SegFormer×2 ＋ U-Net MiT-B2）
       sf   學長 SegFormer-B2（12_seg_train_cv.py；檔案不在就跳過）
       ref  現有標註（SAM 描邊，非術前可得，只當參考上限）
     每種算學長 14/17 的手工特徵（形狀、相對強度、GLCM 紋理），代表切片與多期別平均。
     深度特徵：學長 SegFormer 各折模型（只用沒看過該病人的那一折）在腫瘤範圍內平均第 3、4 層特徵。
  2. 預測病理 MVI：L2 logistic，重複分層 5-fold × 20（同學長 14/17 的切分與模型）。
  3. 預測 NTR（影像組自己的追蹤結局）：
       臨床風險：用大族群（學長 Milan 內切除病人，去重複、排除影像組本人）訓練的 cause-specific 模型，
                 影像組完全沒參與訓練，所以是外部驗證。
       融合：臨床風險 ＋ 預測 MVI，在影像組內以重複 5-fold × 20 配適 Cox，C-index 用 out-of-fold 風險計算。
輸出：results/fusion/imaging_fusion.md、results/fusion/imaging_mvi_auc.csv、results/fusion/imaging_ntr_c.csv
"""
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sksurv.util import Surv

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
SENIOR = ROOT / "hcc-lr-vs-lt"
SEG = SENIOR / "data_clean" / "seg512"
OUT = ROOT / "results" / "fusion"
V3FEAT = ROOT / "results/hao_v3/hao-2d-pipeline/output/v3_unified/features/patient_features.csv"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SENIOR / "analysis"))
SEED = 42
N_REP = 20


def load_module(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, SENIOR / "analysis" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


M14 = load_module("mvi", "14_mvi_pilot.py")
M17 = load_module("mvi_more", "17_mvi_more.py")
M05 = M17.P2
M21 = load_module("headroom", "21_model_headroom.py")
CLIN, IMG, TEX, SHAPE = M14.CLIN, M14.IMG, M17.TEX, M17.SHAPE


# ---------------- 1. 影像特徵 ----------------
def mask_sources(meta: pd.DataFrame, X: np.ndarray, Y: np.ndarray) -> dict:
    src = {"v3": np.load(SEG / "pred_v3.npy") > 127, "ref": Y == 1}
    if all((SEG / f"pred_segformer_fold{k}.npy").exists() for k in sorted(meta.fold.unique())):
        P = np.zeros_like(X)
        for k in sorted(meta.fold.unique()):
            P[meta.fold.values == k] = np.load(SEG / f"pred_segformer_fold{k}.npy")
        src["sf"] = P > 127
        # 兩組 OOF 預測的聯集與交集（兩個模型都沒看過該病人，所以仍是 OOF）
        src["v3∪sf"] = src["v3"] | src["sf"]
    return src


def deep_features(meta: pd.DataFrame, X: np.ndarray, M: np.ndarray, tag: str) -> np.ndarray | None:
    cache = SEG / f"deep_feats_{tag}.npy"
    if cache.exists():
        return np.load(cache)
    if not all((SENIOR / "models" / f"segformer_b2_fold{k}.pt").exists() for k in sorted(meta.fold.unique())):
        return None
    import torch
    import torch.nn.functional as F
    from transformers import SegformerConfig, SegformerForSemanticSegmentation
    dev = torch.device("cuda")
    cfg = SegformerConfig.from_pretrained("nvidia/mit-b2", num_labels=2)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(dev)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(dev)
    feats = np.full((len(meta), 64 + 128 + 320 + 512), np.nan, dtype=np.float32)
    for k in sorted(meta.fold.unique()):
        model = SegformerForSemanticSegmentation(cfg)
        sd = torch.load(SENIOR / "models" / f"segformer_b2_fold{k}.pt")
        model.load_state_dict({n: v.float() for n, v in sd.items()})
        model.to(dev).eval()
        for i in np.where(meta.fold.values == k)[0]:
            m = torch.from_numpy(M[i].astype(np.float32)).view(1, 1, 512, 512).to(dev)
            if m.sum() < M14.MIN_PX:
                continue
            x = torch.from_numpy(X[i]).float().div(255).view(1, 1, 512, 512).to(dev).repeat(1, 3, 1, 1)
            with torch.no_grad():
                hs = model(pixel_values=(x - mean) / std, output_hidden_states=True).hidden_states
            pooled = []
            for h in hs:
                w = F.adaptive_avg_pool2d(m, h.shape[-2:])
                pooled.append(((h * w).sum((2, 3)) / w.sum().clamp(min=1e-6)).squeeze(0).cpu().numpy())
            feats[i] = np.concatenate(pooled)
        del model
        torch.cuda.empty_cache()
    np.save(cache, feats)
    return feats


def patient_features(meta: pd.DataFrame, X: np.ndarray, masks: dict) -> tuple[pd.DataFrame, dict]:
    meta = meta.copy()
    meta["pid"] = meta.patient.astype(int)
    rows = []
    for pid, g in meta.groupby("pid"):
        r = {"pid": pid}
        srcs = g[g.is_source].index
        for tag, M in masks.items():
            rep = pd.DataFrame([{**M14.image_features(X[i], M[i]), **M17.texture_features(X[i], M[i])} for i in srcs]).mean()
            mp = pd.DataFrame([M14.image_features(X[i], M[i]) for i in g.index]).mean()
            r.update({f"{tag}:{k}": rep[k] for k in IMG + TEX})
            r.update({f"{tag}:mp_{k}": mp[k] for k in IMG})
        rows.append(r)
    f = pd.DataFrame(rows)
    deep = {}
    for tag, M in masks.items():
        if tag == "ref":
            continue
        D = deep_features(meta, X, M, tag)
        if D is None:
            continue
        src = meta[meta.is_source]
        deep[tag] = pd.DataFrame(D[src.index], index=src.pid.values).groupby(level=0).mean().iloc[:, 64 + 128:]
    return f, deep


# ---------------- 2. MVI ----------------
def cv_mvi(Xd: np.ndarray, y: np.ndarray, splits, make) -> tuple[list[float], np.ndarray]:
    oof = np.zeros((N_REP, len(y)))
    for j, (tr, te) in enumerate(splits):
        oof[j // 5, te] = make().fit(Xd[tr], y[tr]).predict_proba(Xd[te])[:, 1]
    return [roc_auc_score(y, o) for o in oof], oof.mean(0)


# ---------------- 3. 臨床 NTR 風險（大族群訓練） ----------------
def imaging_clinical() -> pd.DataFrame:
    raw = pd.read_excel(SENIOR / "影像病人臨床資料 去辨識化.xlsx")
    num = lambda s: pd.to_numeric(s.astype(str).str.replace(",", "").str.replace("<", "").str.strip(), errors="coerce")  # noqa: E731
    q = pd.DataFrame({"pid": raw["收案號"]})
    q["age"] = raw["Agen"]
    q["male"] = raw["Sex"].map({1: 1.0, 2: 0.0})
    q["hbv"] = raw["HBsAg"].map({1: 1.0, 2: 0.0})
    q["hcv"] = raw["Anti-HCV"].map({1: 1.0, 2: 0.0})
    q["log_afp"] = np.log10(num(raw["PreopAFP"]).clip(lower=1))
    q["platelet"] = raw["Platelet (×10^9/L)"]
    wbc = num(raw["White blood cell (×109/L)"])
    q["wbc"] = np.where(wbc > 300, wbc / 1000, wbc)
    q["nlr"] = num(raw["Ratio of Neutrophil (%)"]) / num(raw["Ratio of Lymphocyte (%)"]).replace(0, np.nan)
    q["albi"] = np.log10(raw["Bil-T"] * 17.1) * 0.66 + (raw["Alb"] * 10) * -0.085
    q["inr"] = num(raw["INR"])
    q["cp_ge6"] = (raw["CTP_score"] >= 6).astype(float)
    q["multi_tumor"] = (raw["PreOP_number"] >= 2).astype(float)
    q["max_size_cm"] = raw["Pre_TumorA1"]
    q["log_ttv"] = np.log10(raw["TTV_preOP"].clip(lower=0.01))
    q["log_ast"] = np.log10(raw["AST"])
    q["log_alt"] = np.log10(raw["ALT"].clip(lower=1))
    q["icg_r15"] = raw["ICG_R15_percent"]
    n = raw["PreOP_number"]
    q["milan_in"] = ((n == 1) & (q.max_size_cm <= 5)) | ((n >= 2) & (n <= 3) & (q.max_size_cm <= 3))
    return q.groupby("pid", as_index=False).first()


def clinical_risks(q: pd.DataFrame) -> pd.DataFrame:
    """回傳影像組每人的臨床 NTR 風險（越大越危險），模型都只用大族群訓練。"""
    from data import load_surgery
    flags = load_surgery()[["duplicate", "in_imaging"]].reset_index(drop=True)
    c = M21.add_features(M05.load_lr())
    keep = ~flags.duplicate.values[c.lr_row.values] & ~flags.in_imaging.values[c.lr_row.values]
    clean = c[keep].reset_index(drop=True)
    out = pd.DataFrame({"pid": q.pid})
    # 學長 17 的設定：MT 模型、只用來源 X、5 年 CIF
    out["學長 MT（來源 X）"] = M05.at(M05.predict_cif(M05.fit_cr(c[c.source == "X"], M05.FEATS_T), q, M05.FEATS_T), 60)
    # 去重複、排除影像組、全部年代
    out["MT（去重複，全年代）"] = M05.at(M05.predict_cif(M05.fit_cr(clean, M05.FEATS_T), q, M05.FEATS_T), 60)
    y = Surv.from_arrays(event=(clean.ntr_event == 1).values, time=clean.ntr_time.values)
    preds = {}
    for name, (feats, make) in M21.models().items():
        if name == "Cox＋衍生特徵":
            continue  # 影像組缺衍生特徵所需欄位（腫瘤總徑等）
        feats = M21.BASE
        preds[name] = make().fit(clean[feats], y).predict(q[feats])
    out["Cox 17 變項（去重複，全年代）"] = preds["Cox（目前）"]
    out["RSF"] = preds["RSF"]
    out["GB"] = preds["Gradient Boosting"]
    out["集成（Cox、RSF、GB）"] = np.mean([rankdata(preds[k]) / len(q) for k in ("Cox（目前）", "RSF", "Gradient Boosting")], axis=0)
    # 訓練也納入超出 Milan 的切除病人（影像組有一半超出 Milan）
    d = pd.read_csv(SENIOR / "data_clean" / "lr_clean.csv")
    d["lr_row"] = d.index
    a = d[(d.event_type_unknown == 0) & (d.time_bad == 0) & d.ntr_event.notna()].copy()
    a = a[~flags.duplicate.values[a.lr_row.values] & ~flags.in_imaging.values[a.lr_row.values]]
    a["ntr_event"] = a.ntr_event.astype(int)
    a["ntr_time"] = a.ntr_time.clip(lower=0.1)
    a = M21.add_features(M05.prep(a)).reset_index(drop=True)
    ya = Surv.from_arrays(event=(a.ntr_event == 1).values, time=a.ntr_time.values)
    pa = {name: make().fit(a[M21.BASE], ya).predict(q[M21.BASE]) for name, (_, make) in M21.models().items()
          if name != "Cox＋衍生特徵"}
    out["集成（含超出 Milan 訓練）"] = np.mean([rankdata(v) / len(q) for v in pa.values()], axis=0)
    print(f"clinical training: Milan-in clean {len(clean)}, all-LR clean {len(a)}", flush=True)
    return out


def zscore(x: pd.Series) -> pd.Series:
    x = x.astype(float)
    if x.between(0, 1, inclusive="neither").all() and x.nunique() > 2:
        x = np.log(x / (1 - x))
    return (x - x.mean()) / x.std()


def nested_cox_c(s: pd.DataFrame, cols: list[str], n_rep: int = N_REP) -> tuple[float, float, list[float]]:
    """影像組內重複 5-fold：訓練折配適 Cox，測試折算線性預測；每次重複用全部 OOF 風險算 Harrell C。"""
    cs = []
    for r in range(n_rep):
        oof = np.zeros(len(s))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(s, s.E):
            m = CoxPHFitter(penalizer=0.01).fit(s.iloc[tr][["T", "E"] + cols], "T", "E")
            oof[te] = m.predict_log_partial_hazard(s.iloc[te][cols]).values
        cs.append(concordance_index(s["T"], -oof, s["E"]))
    return float(np.mean(cs)), float(np.std(cs, ddof=1)), cs


def boot_c(s: pd.DataFrame, r1: np.ndarray, r0: np.ndarray, n: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(s), len(s))
        b = s.iloc[i]
        if b.E.sum() < 2:
            continue
        d.append(concordance_index(b["T"], -r1[i], b["E"]) - concordance_index(b["T"], -r0[i], b["E"]))
    return tuple(np.percentile(d, [2.5, 97.5]))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(SEG / "meta.csv", dtype={"patient": str})
    X, Y = np.load(SEG / "images.npy"), np.load(SEG / "masks.npy")
    masks = mask_sources(meta, X, Y)
    print("mask sources:", list(masks), flush=True)
    f, deep = patient_features(meta, X, masks)
    clin = M14.load_clinical()
    d = clin.merge(f, on="pid", how="inner")
    v3p = pd.read_csv(V3FEAT, dtype={"patient": str})
    v3p["pid"] = v3p.patient.astype(int)
    V3P = [c for c in v3p.columns if c not in ("patient", "pid")]
    d = d.merge(v3p[["pid"] + V3P].rename(columns={c: f"v3p:{c}" for c in V3P}), on="pid", how="left")
    d = d[d.mvi.notna()].reset_index(drop=True)
    y = d.mvi.values.astype(int)
    print(f"n={len(d)} MVI+={y.sum()}", flush=True)

    # ---- 2. MVI ----
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=N_REP, random_state=SEED).split(d, y))
    designs = {"A 臨床": (CLIN, None)}
    for tag in [t for t in ("v3", "sf", "v3∪sf", "ref") if t in masks]:
        lab = {"v3": "v3 分割", "sf": "學長 SegFormer", "v3∪sf": "v3∪SegFormer", "ref": "現有標註（參考）"}[tag]
        designs[f"臨床＋影像（{lab}）"] = (CLIN + [f"{tag}:{k}" for k in IMG], None)
        designs[f"臨床＋影像＋紋理（{lab}）"] = (CLIN + [f"{tag}:{k}" for k in IMG + TEX], None)
        designs[f"臨床＋多期別平均（{lab}）"] = (CLIN + [f"{tag}:mp_{k}" for k in IMG], None)
        designs[f"臨床＋邊緣形狀（{lab}）"] = (CLIN + [f"{tag}:{k}" for k in SHAPE], None)
        if tag in deep:
            designs[f"臨床＋深度特徵（{lab}）"] = (CLIN, tag)
    designs["臨床＋v3 病人特徵（Hao）"] = (CLIN + [f"v3p:{c}" for c in V3P], None)
    res, probs = [], {}
    for name, (cols, dtag) in designs.items():
        if dtag is None:
            Xd, make = d[cols].values, (lambda: M14.clf())
        else:
            Xd = np.hstack([d[cols].values, deep[dtag].reindex(d.pid).values])
            make = (lambda n=len(cols): M14.Combo(n))
        aucs, p = cv_mvi(Xd, y, splits, make)
        probs[name] = p
        res.append({"model": name, "auc": np.mean(aucs), "sd": np.std(aucs, ddof=1)})
        print(f"  MVI {name}: {np.mean(aucs):.3f}", flush=True)
    res = pd.DataFrame(res)
    pa = probs["A 臨床"]
    res["diff"] = [roc_auc_score(y, probs[m]) - roc_auc_score(y, pa) for m in res.model]
    res["ci"] = ["—" if m == "A 臨床" else "{:+.3f} 至 {:+.3f}".format(*M14.boot_diff(y, probs[m], pa)) for m in res.model]
    res.to_csv(OUT / "imaging_mvi_auc.csv", index=False, encoding="utf-8-sig")

    # ---- 3. NTR ----
    q = imaging_clinical()
    risks = clinical_risks(q)
    s = d[["pid", "t", "ntr", "mvi"] + [f"v3:{k}" for k in SHAPE]].merge(risks, on="pid").merge(q[["pid", "milan_in"]], on="pid")
    for k in SHAPE:
        s[f"v3:{k}"] = s[f"v3:{k}"].fillna(s[f"v3:{k}"].median())
    auto = [m for m in res.model if "參考" not in m and m != "A 臨床"]
    best_mvi = res[res.model.isin(auto)].sort_values("auc").model.iloc[-1]
    for m in ["A 臨床", best_mvi] + [m for m in res.model if "參考" in m][:1]:
        s[f"pMVI:{m}"] = probs[m]
    s = s[s.t.notna() & (s.t > 0)].rename(columns={"t": "T", "ntr": "E"}).reset_index(drop=True)
    rcols = [c for c in risks.columns if c != "pid"]
    rows = []
    for sub_name, sub in [("影像組全部", s), ("其中術前 Milan 內", s[s.milan_in].reset_index(drop=True))]:
        sub = sub.copy()
        for c in rcols + [c for c in sub.columns if c.startswith(("pMVI:", "v3:"))]:
            sub[c] = zscore(sub[c])
        for rc in rcols:  # 外部驗證：直接用大族群模型的風險
            c = concordance_index(sub["T"], -sub[rc], sub["E"])
            rows.append({"cohort": sub_name, "n": len(sub), "ntr": int(sub.E.sum()), "model": f"臨床：{rc}", "kind": "外部（不需配適）",
                         "c": c, "sd": np.nan})
        base = "集成（Cox、RSF、GB）"
        sub["_r"] = sub[base]
        for add_name, add in [("＋病理 MVI（術後才知道，上限）", "mvi"),
                              (f"＋預測 MVI（{best_mvi}）", f"pMVI:{best_mvi}"),
                              ("＋預測 MVI（只用臨床）", "pMVI:A 臨床")] + \
                             [(f"＋預測 MVI（{m[5:]}）", m) for m in sub.columns if m.startswith("pMVI:") and "參考" in m] + \
                             [("＋v3 邊緣形狀三特徵（直接）", [f"v3:{k}" for k in SHAPE])]:
            add = add if isinstance(add, list) else [add]
            c0, sd0, cs0 = nested_cox_c(sub, ["_r"])
            c1, sd1, cs1 = nested_cox_c(sub, ["_r"] + add)
            rows.append({"cohort": sub_name, "n": len(sub), "ntr": int(sub.E.sum()), "model": f"臨床集成 {add_name}",
                         "kind": "影像組內 5-fold×20", "c": c1, "sd": sd1, "base_c": c0,
                         "gain": c1 - c0, "gain_pos_reps": int(np.sum(np.array(cs1) > np.array(cs0)))})
        print(f"{sub_name} done", flush=True)
    ntr = pd.DataFrame(rows)
    ntr.to_csv(OUT / "imaging_ntr_c.csv", index=False, encoding="utf-8-sig")

    md = ["# 影像組融合結果\n",
          f"影像組有病理 MVI 與代表切片的病人 {len(d)} 人（MVI 陽性 {int(y.sum())}）。腫瘤範圍來源：{', '.join(masks)}。\n",
          "## 術前預測病理 MVI（L2 logistic，重複分層 5-fold × 20）\n",
          "| 模型 | AUC（平均 ± SD） | 與只用臨床的差 | 差的 bootstrap 95% CI |", "|---|---|---|---|"]
    for _, r in res.iterrows():
        md.append(f"| {r.model} | {r.auc:.3f} ± {r.sd:.3f} | {r['diff']:+.3f} | {r.ci} |")
    md += ["\n## 預測 NTR（影像組自己的追蹤結局）\n",
           f"臨床模型只用大族群（Milan 內切除，去重複、排除影像組本人）訓練。最好的自動 MVI 模型：{best_mvi}。\n",
           "| 族群 | n | NTR | 模型 | 評估方式 | C-index | 比只用臨床集成 | 20 次中變好的次數 |", "|---|---|---|---|---|---|---|---|"]
    for _, r in ntr.iterrows():
        g = f"{r.gain:+.3f}" if pd.notna(r.get("gain")) else "—"
        k = f"{int(r.gain_pos_reps)}/20" if pd.notna(r.get("gain_pos_reps")) else "—"
        md.append(f"| {r.cohort} | {r.n} | {r.ntr} | {r.model} | {r.kind} | {r.c:.3f} | {g} | {k} |")
    (OUT / "imaging_fusion.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
