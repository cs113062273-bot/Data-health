"""Stage C: pick the final NTR model by repeated-CV, then evaluate it ONCE on
(1) a temporal split (train source block A, 2003-09 -> test blocks B+C) and
(2) the held-out imaging cohort (patients never in training).

Metrics: C-index, IPCW time-dependent AUC at 1/3/5 years (cause-specific: within-Milan
recurrence censors), binary AUC against the project NTR label.  Bootstrap 95% CIs.
"""
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.util import Surv

sys.path.insert(0, str(Path(__file__).parent))
from feats import FULL_FEATURES, base, cohort, engineered  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[2] / "results" / "best"
SEED = 2026
HORIZONS = (12, 36, 60)


def feat(d, kind):
    if kind == "eng":
        x = engineered(d)
    else:
        x = base(d, FULL_FEATURES)
    x["size_sum"] = np.log1p(d.size_sum)
    return x


def coxnet(alpha, l1):
    return lambda: CoxnetSurvivalAnalysis(l1_ratio=l1, alphas=[alpha], fit_baseline_model=False, max_iter=100000)


CANDIDATES = {
    "cox_a0.005_l0.3": ("raw", coxnet(0.005, 0.3)),
    "cox_a0.01_l0.3": ("raw", coxnet(0.01, 0.3)),
    "cox_a0.02_l0.3": ("raw", coxnet(0.02, 0.3)),
    "cox_a0.02_l0.9": ("raw", coxnet(0.02, 0.9)),
    "cox_eng_a0.02_l0.5": ("eng", coxnet(0.02, 0.5)),
    "cox_eng_a0.04_l0.5": ("eng", coxnet(0.04, 0.5)),
    "gbsurv": ("raw", lambda: GradientBoostingSurvivalAnalysis(
        n_estimators=250, learning_rate=0.03, max_depth=2, subsample=0.7, min_samples_leaf=30, random_state=SEED)),
    "gbsurv_eng": ("eng", lambda: GradientBoostingSurvivalAnalysis(
        n_estimators=250, learning_rate=0.03, max_depth=2, subsample=0.7, min_samples_leaf=30, random_state=SEED)),
    "rsf": ("raw", lambda: RandomSurvivalForest(
        n_estimators=400, min_samples_leaf=25, max_features=0.4, n_jobs=8, random_state=SEED)),
}


def fit_predict(make, xtr, ytr, xte):
    imp = SimpleImputer(strategy="median").fit(xtr)
    sc = StandardScaler().fit(imp.transform(xtr))
    m = make().fit(sc.transform(imp.transform(xtr)), ytr)
    return m.predict(sc.transform(imp.transform(xte))), (imp, sc, m)


def rank01(v):
    return (rankdata(v) - 1) / (len(v) - 1)


def scores(t, e, risk, y_train=None, n_boot=1000):
    y = Surv.from_arrays(e.astype(bool), t)
    ytr = y if y_train is None else y_train
    out = {"n": int(len(t)), "events": int(e.sum()),
           "c_index": concordance_index_censored(e.astype(bool), t, risk)[0],
           "binary_auc": roc_auc_score(e, risk)}
    for h in HORIZONS:
        out[f"auc_{h // 12}y"] = cumulative_dynamic_auc(ytr, y, risk, [h])[0][0]
    rng = np.random.default_rng(SEED)
    boots = {k: [] for k in ("c_index", "auc_1y", "auc_3y", "auc_5y")}
    for _ in range(n_boot):
        k = rng.integers(0, len(t), len(t))
        if e[k].sum() < 5:
            continue
        yk = Surv.from_arrays(e[k].astype(bool), t[k])
        try:
            boots["c_index"].append(concordance_index_censored(e[k].astype(bool), t[k], risk[k])[0])
            for h in HORIZONS:
                boots[f"auc_{h // 12}y"].append(cumulative_dynamic_auc(yk, yk, risk[k], [h])[0][0])
        except Exception:  # noqa: BLE001
            pass
    for k, v in boots.items():
        if v:
            out[f"{k}_ci"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return out


def main():
    s, c, img = cohort()
    c = c[c.dfs_month.notna()].reset_index(drop=True)
    img = img[img.dfs_month.notna()].reset_index(drop=True)
    t, e = c.dfs_month.clip(lower=0.1).to_numpy(), c.ntr.to_numpy().astype(int)
    y = Surv.from_arrays(e.astype(bool), t)
    xs = {k: feat(c, k) for k in ("raw", "eng")}

    # ---- selection by repeated CV (3 x 5-fold) ------------------------------------------------
    oof = {}
    rows = []
    for name, (kind, make) in CANDIDATES.items():
        x = xs[kind]
        r = np.zeros(len(c))
        for rep in range(3):
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED + rep).split(x, e):
                p, _ = fit_predict(make, x.iloc[tr], y[tr], x.iloc[te])
                r[te] += rank01(p) / 3
        oof[name] = r
        sc = scores(t, e, r, n_boot=0)
        rows.append({"model": name, **{k: v for k, v in sc.items() if not k.endswith("_ci")}})
        print(rows[-1], flush=True)
    # fixed ensemble recipe, declared before looking at the hold-outs: best Cox + gbsurv + rsf
    cv = pd.DataFrame(rows).set_index("model")
    best_cox = cv.loc[[m for m in cv.index if m.startswith("cox")], "c_index"].idxmax()
    members = [best_cox, "gbsurv", "rsf"]
    ens = np.mean([rank01(oof[m]) for m in members], axis=0)
    rows.append({"model": "ENSEMBLE(" + "+".join(members) + ")", **scores(t, e, ens, n_boot=0)})
    cv = pd.DataFrame(rows)
    cv.to_csv(OUT / "final_cv.csv", index=False)
    print(cv.round(4).to_string())
    final_names = {"single": best_cox, "ensemble": members}

    # ---- temporal: train source block A (2003-09), test blocks B+C ----------------------------
    early = (c.block == "A").to_numpy()

    def run(train_idx, test_df, xs_test, label, y_tr_override=None):
        res = {}
        preds = {}
        for nm in set(members):
            kind, make = CANDIDATES[nm]
            p, _ = fit_predict(make, xs[kind].iloc[train_idx], y[train_idx], xs_test[kind])
            preds[nm] = p
        tt, ee = test_df.dfs_month.clip(lower=0.1).to_numpy(), test_df.ntr.to_numpy().astype(int)
        ytr = y[train_idx]
        res["single"] = scores(tt, ee, preds[best_cox], ytr)
        res["ensemble"] = scores(tt, ee, np.mean([rank01(preds[m]) for m in members], axis=0), ytr)
        # reference scores: old score, tumor size, Milan
        refs = {"old_score": engineered(test_df)["old_score"].to_numpy(),
                "tumor_size": test_df.tumor_size.fillna(test_df.tumor_size.median()).to_numpy(),
                "beyond_milan": test_df.beyond_milan_preop.fillna(0).to_numpy()}
        for k, v in refs.items():
            res[k] = scores(tt, ee, v, ytr)
        print(label, json.dumps({k: {m: (round(x, 3) if isinstance(x, float) else x)
                                      for m, x in v.items() if not m.endswith("_ci")}
                                 for k, v in res.items()}, indent=1))
        return res

    report = {"selection": final_names, "cv": cv.to_dict("records")}
    xt = {k: feat(c[~early], k) for k in ("raw", "eng")}
    report["temporal_A_to_BC"] = run(np.where(early)[0], c[~early].reset_index(drop=True), xt, "TEMPORAL")

    # ---- imaging hold-out: train on all non-imaging patients ---------------------------------
    xi = {k: feat(img, k) for k in ("raw", "eng")}
    report["imaging_holdout"] = run(np.arange(len(c)), img, xi, "IMAGING")
    (OUT / "final_eval.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")

    # ---- deployable model fit on everyone (clinical cohort + imaging patients) ---------------
    allc = pd.concat([c, img], ignore_index=True)
    ta, ea = allc.dfs_month.clip(lower=0.1).to_numpy(), allc.ntr.to_numpy().astype(int)
    ya = Surv.from_arrays(ea.astype(bool), ta)
    bundle = {"members": members, "fitted": {}, "oof_ref": {m: np.sort(oof[m]) for m in members}}
    for nm in set(members):
        kind, make = CANDIDATES[nm]
        _, fitted = fit_predict(make, feat(allc, kind), ya, feat(allc, kind).iloc[:5])
        bundle["fitted"][nm] = (kind, fitted)
    joblib.dump(bundle, OUT / "ntr_model.joblib")
    pd.DataFrame({"oof_risk": ens, "t": t, "e": e}).to_csv(OUT / "final_oof_ensemble.csv", index=False)


if __name__ == "__main__":
    main()
