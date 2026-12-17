"""Stage A: model search for NTR (binary, resection cohort, de-duplicated, imaging patients held out).

Selection uses repeated stratified 5-fold CV only.  The temporal split and the imaging
hold-out are NOT touched here; see final_eval.py.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from feats import FULL_FEATURES, base, cohort, engineered  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[2] / "results" / "best"
SEED = 2026


def lr(c, pen="l2"):
    return lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 LogisticRegression(C=c, penalty=pen, solver="liblinear", max_iter=3000))


ZOO = {
    "lr_C0.03": lr(0.03), "lr_C0.1": lr(0.1), "lr_C0.3": lr(0.3), "lr_l1_C0.1": lr(0.1, "l1"),
    "lgbm_a": lambda: LGBMClassifier(n_estimators=300, learning_rate=0.01, num_leaves=7, min_child_samples=40,
                                     subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5,
                                     random_state=SEED, verbose=-1),
    "lgbm_b": lambda: LGBMClassifier(n_estimators=600, learning_rate=0.005, num_leaves=4, min_child_samples=60,
                                     subsample=0.7, subsample_freq=1, colsample_bytree=0.5, reg_lambda=20,
                                     random_state=SEED, verbose=-1),
    "xgb_d3": lambda: XGBClassifier(n_estimators=400, learning_rate=0.01, max_depth=3, min_child_weight=10,
                                    subsample=0.7, colsample_bytree=0.6, reg_lambda=10, random_state=SEED,
                                    tree_method="hist", n_jobs=8),
    "cat_d4": lambda: CatBoostClassifier(iterations=500, learning_rate=0.02, depth=4, l2_leaf_reg=10,
                                         random_seed=SEED, verbose=0, thread_count=8),
    "cat_d6": lambda: CatBoostClassifier(iterations=500, learning_rate=0.02, depth=6, l2_leaf_reg=15,
                                         random_seed=SEED, verbose=0, thread_count=8),
    "rf": lambda: make_pipeline(SimpleImputer(strategy="median"),
                                RandomForestClassifier(n_estimators=500, min_samples_leaf=15, max_features=0.4,
                                                       random_state=SEED, n_jobs=8)),
    "et": lambda: make_pipeline(SimpleImputer(strategy="median"),
                                ExtraTreesClassifier(n_estimators=500, min_samples_leaf=15, max_features=0.5,
                                                     random_state=SEED, n_jobs=8)),
}


def oof(make, x, y, repeats, seed0=SEED):
    """Per-repeat out-of-fold predictions, shape (repeats, n)."""
    out = np.zeros((repeats, len(y)))
    for r in range(repeats):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed0 + r).split(x, y):
            out[r, te] = make().fit(x.iloc[tr], y[tr]).predict_proba(x.iloc[te])[:, 1]
    return out


def main():
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    _, c, _ = cohort()
    y = c.ntr.to_numpy().astype(int)
    sets = {"raw": base(c, FULL_FEATURES), "eng": engineered(c)}
    rows, preds = [], {}
    for fs, x in sets.items():
        for name, make in ZOO.items():
            t = time.time()
            p = oof(make, x, y, repeats)
            aucs = [roc_auc_score(y, p[r]) for r in range(repeats)]
            rows.append({"features": fs, "model": name, "auc_mean": np.mean(aucs), "auc_sd": np.std(aucs),
                         "auc_of_avg": roc_auc_score(y, p.mean(0)), "sec": time.time() - t})
            preds[f"{fs}|{name}"] = p.mean(0)
            print(rows[-1], flush=True)
    res = pd.DataFrame(rows).sort_values("auc_of_avg", ascending=False)
    res.to_csv(OUT / "search_cv.csv", index=False)
    pd.DataFrame(preds).assign(y=y).to_csv(OUT / "search_oof.csv", index=False)
    print(res.to_string())


if __name__ == "__main__":
    main()
