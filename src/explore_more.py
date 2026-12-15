"""Second pass: things not tried in the first round.  Every result is reported."""
import json

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from data import FULL_FEATURES, RESULTS, load_imaging, load_surgery
from train_clinical import cv_predict, metrics, prepare
from train_image import cv_frozen, extract, load_images, logit
from train_tumor import V3, handcrafted_head, load_rois, mask_features

out = {}

# ---------- 1. clinical model variants (same CV as before) ----------
s = load_surgery()
c = s[~s.duplicate & ~s.in_imaging & s.ntr.notna()].reset_index(drop=True)
x, y = prepare(c, FULL_FEATURES), c.ntr.to_numpy().astype(int)
variants = {
    "logistic_C0.1 (current)": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                                     LogisticRegression(C=0.1, max_iter=5000)),
    "logistic_splines": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                              SplineTransformer(n_knots=4, degree=2),
                                              LogisticRegression(C=0.05, max_iter=5000)),
}
for lr_, leaves, n in [(0.01, 4, 400), (0.02, 7, 300), (0.005, 15, 600), (0.01, 3, 800)]:
    variants[f"lgbm_lr{lr_}_leaves{leaves}_n{n}"] = (
        lambda lr_=lr_, leaves=leaves, n=n: LGBMClassifier(
            n_estimators=n, learning_rate=lr_, num_leaves=leaves, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5,
            random_state=0, verbose=-1))
oof = {}
for name, make in variants.items():
    oof[name] = cv_predict(make, x, y, repeats=3)
    print(f"clinical {name}: {roc_auc_score(y, oof[name]):.3f}", flush=True)
ens = np.mean([pd.Series(v).rank().to_numpy() for v in oof.values()], axis=0)
print(f"clinical rank-average ensemble: {roc_auc_score(y, ens):.3f}")
out["clinical_variants_cv_auc"] = {k: roc_auc_score(y, v) for k, v in oof.items()}
out["clinical_variants_cv_auc"]["ensemble"] = roc_auc_score(y, ens)

# ---------- 2. imaging cohort: more targets, more image features ----------
d = load_imaging()
d = d[d.recur.notna()].reset_index(drop=True)
rois, roi_owner = load_rois(d.patient_id)
whole, whole_owner = load_images(d.patient_id)
d = d[d.patient_id.isin(roi_owner)].reset_index(drop=True)
ids = d.patient_id.to_numpy()
bundle = joblib.load(RESULTS / "clinical_full.joblib")
p_clin = bundle["model"].predict_proba(prepare(d, bundle["features"]))[:, 1]

hao = pd.read_csv(V3 / "features" / "patient_features.csv", dtype={"patient": str})
hao["patient"] = hao.patient.astype(int)
hao_x = hao.set_index("patient").reindex(ids).to_numpy(float)
mask_x, _ = mask_features(ids)
feature_sets = {
    "phase_enhancement (hao patient_features)": (hao_x, handcrafted_head),
    "mask_shape_texture": (mask_x, handcrafted_head),
    "roi_convnext": (extract(rois, roi_owner, ids, "convnext_tiny"), None),
    "whole_convnext": (extract(whole, whole_owner, ids, "convnext_tiny"), None),
}
early = (d.recur == 1) & (d.dfs_month <= 24)
targets = {
    "NTR": d.ntr,
    "any_recurrence": d.recur,
    "early_recurrence_24m": early.astype(float).where(early | (d.dfs_month > 24)),
}
out["imaging"] = {}
for t_name, t in targets.items():
    k = t.notna().to_numpy()
    yt = t[k].astype(int).to_numpy()
    row = {"n": int(k.sum()), "events": int(yt.sum()),
           "clinical_risk_auc": roc_auc_score(yt, p_clin[k])}
    print(f"\n[{t_name}] n={k.sum()} events={yt.sum()} clinical {row['clinical_risk_auc']:.3f}")
    for f_name, (fx, h) in feature_sets.items():
        p_img, p_fus = cv_frozen(fx[k], logit(p_clin[k]), yt, make_head=h)
        row[f_name] = {"image": metrics(yt, p_img), "fusion": metrics(yt, p_fus)}
        print(f"  {f_name}: image {row[f_name]['image']['auc']:.3f} "
              f"{np.round(row[f_name]['image']['auc_ci'], 2)}  fusion {row[f_name]['fusion']['auc']:.3f}",
              flush=True)
    out["imaging"][t_name] = row

# ---------- 3. does the image-derived tumour area track measured size? ----------
pf = hao.set_index("patient").reindex(ids)
rho_size = spearmanr(pf.max_area_frac_body, d.tumor_size, nan_policy="omit")
rho_ttv = spearmanr(pf.max_area_frac_body, d.ttv, nan_policy="omit")
print(f"\nimage tumour area vs measured size: rho={rho_size.statistic:.2f}; vs TTV rho={rho_ttv.statistic:.2f}")
out["image_area_vs_measured"] = {"size_rho": rho_size.statistic, "ttv_rho": rho_ttv.statistic}
for name, v in [("measured size", d.tumor_size.to_numpy()), ("image area", pf.max_area_frac_body.to_numpy())]:
    k = d.ntr.notna().to_numpy() & ~np.isnan(v)
    print(f"NTR AUC of {name} alone: {roc_auc_score(d.ntr.to_numpy()[k], v[k]):.3f}")
    out[f"ntr_auc_{name}"] = roc_auc_score(d.ntr.to_numpy()[k], v[k])

(RESULTS / "explore_more.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
