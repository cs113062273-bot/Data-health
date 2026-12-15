import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "C:/Users/chinh/Desktop/Data-health/src/fusion")
import numpy as np, pandas as pd
import old_score_models as OS
IF = OS.IF
sys.stdout.reconfigure(encoding="utf-8")
meta = pd.read_csv(IF.SEG / "meta.csv", dtype={"patient": str})
X, Y = np.load(IF.SEG / "images.npy"), np.load(IF.SEG / "masks.npy")
masks = {k: v for k, v in IF.mask_sources(meta, X, Y).items() if k in ("v3", "ref")}
f, _ = IF.patient_features(meta, X, masks)
q = OS.imaging_cohort()
risks = pd.read_csv(IF.OUT / "old_score_imaging_risks.csv")
d = q.merge(f, on="pid").merge(risks[["pid", "NTR|全部切除|1"]], on="pid")
d = d[d.t.notna() & (d.t > 0)].rename(columns={"t": "T", "ntr": "E", "NTR|全部切除|1": "clin"}).reset_index(drop=True)
print("n", len(d), "events", int(d.E.sum()), "img cols", [c for c in f.columns][:6])
v3 = [f"v3:{k}" for k in IF.IMG]; ref = [f"ref:{k}" for k in IF.IMG]
for c in v3 + ref + ["clin"]:
    x = d[c].astype(float); x = x.fillna(x.median())
    d[c] = ((x - x.mean()) / x.std()).fillna(0) if x.std() > 0 else 0.0
print(d[v3+ref].isna().sum().sum(), d[v3+ref].std().round(2).to_dict())
from lifelines.utils import concordance_index
from lifelines import CoxPHFitter
from sklearn.model_selection import StratifiedKFold
def nc(s, cols, n_rep=20):
    cs=[]
    for r in range(n_rep):
        oof=np.zeros(len(s))
        for tr,te in StratifiedKFold(5,shuffle=True,random_state=42+r).split(s,s.E):
            m=CoxPHFitter(penalizer=0.1).fit(s.iloc[tr][["T","E"]+cols],"T","E")
            oof[te]=m.predict_log_partial_hazard(s.iloc[te][cols]).values
        cs.append(concordance_index(s["T"],-oof,s["E"]))
    return float(np.mean(cs)), float(np.std(cs,ddof=1)), cs
area = [c for c in f.columns if c.startswith("v3:") and ("area" in c or "diam" in c)]
print("area-like cols", area)
for lab, sub in [("全部", d), ("Milan 內", d[d.milan_in.astype(bool)].reset_index(drop=True))]:
    for name, cols in [("只看影像 v3", v3), ("只看影像 現有標註(參考)", ref), ("臨床外部風險(不需配適)", None), ("臨床+影像 v3", ["clin"] + v3)]:
        if cols is None:
            print(lab, name, round(concordance_index(sub["T"], -sub["clin"], sub["E"]), 3)); continue
        m, s, _ = nc(sub, cols)
        print(lab, len(sub), int(sub.E.sum()), name, f"{m:.3f} ± {s:.3f}", flush=True)
