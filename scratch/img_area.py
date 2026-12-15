import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "C:/Users/chinh/Desktop/Data-health/src/fusion")
import numpy as np, pandas as pd
import old_score_models as OS
from lifelines.utils import concordance_index
IF = OS.IF
sys.stdout.reconfigure(encoding="utf-8")
meta = pd.read_csv(IF.SEG / "meta.csv", dtype={"patient": str})
X, Y = np.load(IF.SEG / "images.npy"), np.load(IF.SEG / "masks.npy")
masks = IF.mask_sources(meta, X, Y)
print(list(masks), masks["v3"].shape, meta.columns.tolist())
q = OS.imaging_cohort()
risks = pd.read_csv(IF.OUT / "old_score_imaging_risks.csv")
for k in ("v3", "ref"):
    a = (masks[k].reshape(len(meta), -1) > 0).sum(1)
    m = meta.assign(area=a).groupby("patient").area.max().rename(f"{k}_area").reset_index().rename(columns={"patient": "pid"})
    m["pid"] = m.pid.astype(q.pid.dtype) if q.pid.dtype != object else m.pid
    q = q.merge(m, on="pid", how="left")
d = q.merge(risks[["pid", "NTR|全部切除|1"]], on="pid")
d = d[d.t.notna() & (d.t > 0)]
print("n", len(d), d.v3_area.notna().sum())
print("corr v3 vs ref area", d[["v3_area","ref_area","max_size_cm"]].corr(method="spearman").round(2).to_dict() if "max_size_cm" in d else d[["v3_area","ref_area"]].corr(method="spearman").round(2))
for lab, sub in [("全部", d), ("Milan 內", d[d.milan_in.astype(bool)])]:
    for c in ("v3_area", "ref_area"):
        s = sub[sub[c].notna()]
        print(lab, len(s), int(s.ntr.sum()), c, round(concordance_index(s.t, -s[c], s.ntr), 3))
for lab, sub in [("全部", d), ("Milan 內", d[d.milan_in.astype(bool)])]:
    s = sub[sub.max_size_cm.notna() & sub.v3_area.notna()]
    print(lab, len(s), "chart max_size", round(concordance_index(s.t, -s.max_size_cm, s.ntr), 3), "clin", round(concordance_index(s.t, -s["NTR|全部切除|1"], s.ntr), 3))
