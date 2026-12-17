"""Stage B: time-to-NTR (cause-specific) models, out-of-fold, same cohort as search.py.

Reports C-index, binary AUC against the project's NTR label, and IPCW time-dependent AUC at
1/3/5 years.  Selection by CV only.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.util import Surv

sys.path.insert(0, str(Path(__file__).parent))
from feats import FULL_FEATURES, base, cohort  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[2] / "results" / "best"
SEED = 2026


def features(c, extra):
    x = base(c, FULL_FEATURES)
    if extra:
        x["size_sum"] = np.log1p(c.size_sum)
    return x


MODELS = {
    "coxnet_a0.1": lambda: CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.1, n_alphas=1, alphas=[0.05],
                                                   fit_baseline_model=False),
    "coxnet_a0.02": lambda: CoxnetSurvivalAnalysis(l1_ratio=0.3, alphas=[0.02], fit_baseline_model=False),
    "rsf": lambda: RandomSurvivalForest(n_estimators=400, min_samples_leaf=25, max_features=0.4, n_jobs=8,
                                        random_state=SEED),
    "gbsurv": lambda: GradientBoostingSurvivalAnalysis(n_estimators=250, learning_rate=0.03, max_depth=2,
                                                       subsample=0.7, min_samples_leaf=30, random_state=SEED),
}


def main():
    _, c, _ = cohort()
    c = c[c.dfs_month.notna()].reset_index(drop=True)
    t = c.dfs_month.clip(lower=0.1).to_numpy()
    e = c.ntr.to_numpy().astype(int)
    y = Surv.from_arrays(e.astype(bool), t)
    rows, risks = [], {}
    for extra in (False, True):
        x = features(c, extra)
        for name, make in MODELS.items():
            risk = np.zeros(len(c))
            for r in range(2):
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(x, e):
                    imp = SimpleImputer(strategy="median").fit(x.iloc[tr])
                    sc = StandardScaler().fit(imp.transform(x.iloc[tr]))
                    a, b = sc.transform(imp.transform(x.iloc[tr])), sc.transform(imp.transform(x.iloc[te]))
                    m = make().fit(a, y[tr])
                    risk[te] += pd.Series(m.predict(b)).rank(pct=True).to_numpy() / 2
            ci = concordance_index_censored(e.astype(bool), t, risk)[0]
            row = {"extra": extra, "model": name, "c_index": ci, "binary_auc": roc_auc_score(e, risk)}
            for yr in (1, 3, 5):
                ok = t > 0  # all patients; evaluation times inside follow-up range
                try:
                    row[f"auc_{yr}y"] = cumulative_dynamic_auc(y, y, risk, [yr * 12])[0][0]
                except Exception as ex:  # noqa: BLE001
                    row[f"auc_{yr}y"] = np.nan
            rows.append(row)
            risks[f"{int(extra)}|{name}"] = risk
            print(row, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "survival_cv.csv", index=False)
    pd.DataFrame(risks).assign(t=t, e=e).to_csv(OUT / "survival_oof.csv", index=False)


if __name__ == "__main__":
    main()
