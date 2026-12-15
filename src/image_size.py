"""Can the image replace manual tumour measurement?  Estimate size/TTV from the
segmentation mask area (cross-fitted mapping), feed it to the clinical model."""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from data import RESULTS, _derived, load_imaging
from train_clinical import metrics, prepare
from train_tumor import V3

d = load_imaging()
d = d[d.ntr.notna()].reset_index(drop=True)
h = pd.read_csv(V3 / "features" / "patient_features.csv")
h["patient"] = h.patient.astype(int)
area = np.log(h.set_index("patient").max_area_frac_body.reindex(d.patient_id).to_numpy())
estimate = {}
for col in ["tumor_size", "ttv"]:
    target = np.log(d[col].to_numpy())
    est = np.full(len(d), np.nan)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(d):
        ok = np.isfinite(target[tr])
        est[te] = np.exp(LinearRegression().fit(area[tr][ok, None], target[tr][ok]).predict(area[te, None]))
    estimate[col] = est
print(f"size error median {np.nanmedian(np.abs(estimate['tumor_size'] - d.tumor_size)):.2f} cm "
      f"(measured median {d.tumor_size.median():.2f} cm)")

bundle = joblib.load(RESULTS / "clinical_shared.joblib")
y = d.ntr.astype(int).to_numpy()
e = _derived(d.assign(**estimate))
print(f"pre-op Milan status agrees: {(e.beyond_milan_preop == d.beyond_milan_preop).mean():.3f}")
for name, frame in [("measured tumour", d), ("image-estimated tumour", e)]:
    m = metrics(y, bundle["model"].predict_proba(prepare(frame, bundle["features"]))[:, 1])
    print(f"clinical + {name}: AUC {m['auc']:.3f} {np.round(m['auc_ci'], 3)}")
