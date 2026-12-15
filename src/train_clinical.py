"""Stage 1: pre-operative clinical model for non-transplantable recurrence (NTR).

Training cohort = resection patients, de-duplicated, EXCLUDING everyone who also
appears in the imaging cohort, so the imaging patients stay a true held-out set.
"""
import json

import joblib
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import FULL_FEATURES, RESULTS, SHARED_FEATURES, load_imaging, load_surgery

SEED = 42
SKEWED = ["wbc", "platelet", "nlr", "bilirubin", "ast", "alt", "icg_r15", "fib4", "tumor_size"]


def logistic():
    # No missing-value indicators: missingness tracks the source file, not the patient.
    return make_pipeline(SimpleImputer(strategy="median"),
                         StandardScaler(),
                         LogisticRegression(C=0.1, max_iter=5000))


MODELS = {
    "logistic": logistic,
    "random_forest": lambda: make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=600, min_samples_leaf=20,
                               max_features="sqrt", random_state=SEED, n_jobs=-1)),
    "lightgbm": lambda: LGBMClassifier(n_estimators=250, learning_rate=0.01, num_leaves=7,
                                       min_child_samples=40, subsample=0.8, subsample_freq=1,
                                       colsample_bytree=0.8, reg_lambda=5, random_state=SEED,
                                       verbose=-1),
}


def prepare(d, features):
    x = d[features].astype(float).copy()
    for c in SKEWED:
        if c in x:
            x[c] = np.log1p(x[c].clip(lower=0))
    return x


def cv_predict(make, x, y, repeats=5):
    """Out-of-fold probabilities averaged over repeated stratified 5-fold CV."""
    out = np.zeros(len(y))
    for r in range(repeats):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(x, y):
            out[te] += make().fit(x.iloc[tr], y[tr]).predict_proba(x.iloc[te])[:, 1]
    return out / repeats


def metrics(y, p, threshold=None, n_boot=2000):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(n_boot):
        k = rng.integers(0, len(y), len(y))
        if 0 < y[k].sum() < len(k):
            boot.append(roc_auc_score(y[k], p[k]))
    out = {"n": int(len(y)), "events": int(y.sum()),
           "auc": roc_auc_score(y, p),
           "auc_ci": [float(v) for v in np.percentile(boot, [2.5, 97.5])],
           "auprc": average_precision_score(y, p), "prevalence": float(y.mean())}
    if threshold is not None:
        pred = p >= threshold
        out.update(threshold=float(threshold),
                   sensitivity=float(pred[y == 1].mean()),
                   specificity=float((~pred[y == 0]).mean()),
                   accuracy=float((pred == y).mean()),
                   accuracy_if_always_negative=float(1 - y.mean()))
        if p.min() >= 0 and p.max() <= 1:
            out["brier"] = brier_score_loss(y, p)
    return out


def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return thr[np.argmax(tpr - fpr)]


def cox_cindex(d, features):
    """Cause-specific Cox for time to NTR; recurrence within Milan censors at that time."""
    d = d[d.dfs_month.notna()].reset_index(drop=True)
    x = prepare(d, features)
    x = x.loc[:, [c for c in x if c not in ("albi", "fib4")]]
    t = d.dfs_month.clip(lower=0.1).to_numpy()
    e = d.ntr.to_numpy().astype(int)
    risk = np.zeros(len(d))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, e):
        imp = SimpleImputer(strategy="median").fit(x.iloc[tr])
        sc = StandardScaler().fit(imp.transform(x.iloc[tr]))
        a = pd.DataFrame(sc.transform(imp.transform(x.iloc[tr])), columns=x.columns)
        b = pd.DataFrame(sc.transform(imp.transform(x.iloc[te])), columns=x.columns)
        a["t"], a["e"] = t[tr], e[tr]
        cox = CoxPHFitter(penalizer=0.05).fit(a, "t", "e")
        risk[te] = cox.predict_log_partial_hazard(b).to_numpy()
    return float(concordance_index(t, -risk, e))


def main():
    s = load_surgery()
    usable = s[~s.duplicate & ~s.in_imaging]
    cohort = usable[usable.ntr.notna()].reset_index(drop=True)
    img = load_imaging()
    img = img[img.ntr.notna()].reset_index(drop=True)
    y, y_img = cohort.ntr.to_numpy().astype(int), img.ntr.to_numpy().astype(int)

    report = {"flow": {
        "surgery_rows": len(s), "duplicate_rows": int(s.duplicate.sum()),
        "rows_matching_imaging_patients": int(s.in_imaging.sum()),
        "unknown_ntr_status": int(usable.ntr.isna().sum()),
        "clinical_training_n": len(cohort), "clinical_training_events": int(y.sum()),
        "imaging_n": len(img), "imaging_events": int(y_img.sum())}}

    # Rule-based baselines.
    baselines = {
        "preop_beyond_milan": cohort.beyond_milan_preop.fillna(0),
        "size_gt3_plus_multiple": (cohort.tumor_size > 3).astype(int)
        + (cohort.tumor_number > 1).astype(int),
        "tumor_size_only": cohort.tumor_size.fillna(cohort.tumor_size.median()),
    }
    report["baselines_cv_cohort"] = {k: metrics(y, v.to_numpy(float)) for k, v in baselines.items()}

    for set_name, features in [("full", FULL_FEATURES), ("shared", SHARED_FEATURES)]:
        x, x_img = prepare(cohort, features), prepare(img, features)
        block = {}
        oof = {}
        for name, make in MODELS.items():
            oof[name] = cv_predict(make, x, y)
            thr = youden(y, oof[name])
            final = make().fit(x, y)
            early = (cohort.block == "A").to_numpy()
            later = make().fit(x[early], y[early]).predict_proba(x[~early])[:, 1]
            block[name] = {
                "cross_validation": metrics(y, oof[name], thr),
                "temporal_train_2003_09_test_2009_18": metrics(y[~early], later),
                "heldout_imaging_cohort": metrics(y_img, final.predict_proba(x_img)[:, 1], thr),
                "auc_by_source_block": {
                    b: float(roc_auc_score(y[cohort.block == b], oof[name][cohort.block == b]))
                    for b in "ABC"},
            }
        best = max(block, key=lambda m: block[m]["cross_validation"]["auc"])
        block["best_by_cv"] = best
        block["cox_time_to_ntr_cindex_cv"] = cox_cindex(cohort, features)

        # Sensitivity analysis: NTR within 24 months, drop patients censored earlier.
        known = (cohort.dfs_month >= 24) | (cohort.recur == 1)
        y2 = ((cohort.ntr == 1) & (cohort.dfs_month <= 24)).to_numpy().astype(int)
        k = known.to_numpy()
        block["ntr_within_24_months_logistic"] = metrics(
            y2[k], cv_predict(logistic, x[k].reset_index(drop=True), y2[k]))
        report[set_name] = block

        # Risk tiers (tertiles of out-of-fold risk) for the best model.
        p = oof[best]
        cuts = np.quantile(p, [1 / 3, 2 / 3])
        tier = np.digitize(p, cuts)
        block["risk_tiers"] = {
            "cutpoints": cuts.tolist(),
            "observed": {n: {"n": int((tier == k).sum()), "ntr_rate": float(y[tier == k].mean())}
                         for k, n in enumerate(["low", "intermediate", "high"])}}
        final = MODELS[best]().fit(x, y)
        joblib.dump({"model": final, "features": features, "cutpoints": cuts, "name": best},
                    RESULTS / f"clinical_{set_name}.joblib")
        pd.DataFrame({"row": usable.index[usable.ntr.notna()], "oof_risk": p}).to_csv(
            RESULTS / f"oof_{set_name}.csv", index=False)

        if set_name == "full":
            lr = logistic().fit(x, y)
            coef = lr[-1].coef_[0]
            report["logistic_odds_ratio_per_sd"] = {
                f: float(np.exp(c)) for f, c in sorted(zip(features, coef), key=lambda z: -abs(z[1]))}
            report["_roc"] = {"y": y.tolist(), "p": {m: oof[m].round(5).tolist() for m in oof}}

    roc = report.pop("_roc")
    (RESULTS / "clinical_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(5.5, 5.5))
    curves = dict(roc["p"], **{"size>3 + multiple": baselines["size_gt3_plus_multiple"],
                               "pre-op Milan": baselines["preop_beyond_milan"]})
    for name, p in curves.items():
        fpr, tpr, _ = roc_curve(roc["y"], p)
        plt.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(roc['y'], p):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("1 - specificity")
    plt.ylabel("sensitivity")
    plt.title("NTR after resection (cross-validated)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS / "roc_clinical.png", dpi=160)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
