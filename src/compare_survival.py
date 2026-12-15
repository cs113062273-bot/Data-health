"""Stage 2 (PRELIMINARY): overall survival, resection vs transplant, by NTR risk tier.

Risk tiers come from the Stage-1 model on variables both sheets share.  Groups are
balanced with propensity-score overlap weights.  This is observational data: the
hazard ratios describe associations, not what would happen if treatment changed.
"""
import joblib
import matplotlib
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from data import RESULTS, load_surgery, load_transplant
from train_clinical import prepare

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TIERS = ["low", "intermediate", "high"]
BALANCE = ["age", "male", "hbsag", "hcv", "log_afp", "wbc", "platelet", "nlr", "inr",
           "albumin", "bilirubin", "tumor_size", "tumor_number", "log_ttv"]


def cohorts():
    bundle = joblib.load(RESULTS / "clinical_shared.joblib")

    def score(d):
        return bundle["model"].predict_proba(prepare(d, bundle["features"]))[:, 1]

    s = load_surgery()
    s["risk"] = score(s)
    oof = pd.read_csv(RESULTS / "oof_shared.csv")     # cross-fitted for training rows
    s.loc[oof["row"], "risk"] = oof.oof_risk.to_numpy()
    s = s[~s.duplicate].assign(transplant=0)
    t = load_transplant()
    t["risk"] = score(t)
    t = t[~t.prior_treatment].assign(transplant=1)
    d = pd.concat([s, t], ignore_index=True)
    d["tier"] = np.digitize(d.risk, bundle["cutpoints"])
    keep = ((d.age >= 18) & d.tumor_size.notna() & d.tumor_number.notna()
            & d.os_event.notna() & (d.os_month > 0)
            & ~(d.child_score > 6))
    return d[keep].reset_index(drop=True)


def overlap_weights(d):
    x = prepare(d, BALANCE)
    x = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(x))
    z = d.transplant.to_numpy()
    ps = LogisticRegression(C=1e6, max_iter=10000).fit(x, z).predict_proba(x)[:, 1]
    return np.where(z == 1, 1 - ps, ps)


def smd(d, w):
    x = prepare(d, BALANCE)
    x = x.fillna(x.median())
    z = d.transplant.to_numpy() == 1
    out = {}
    for c in x:
        v = x[c].to_numpy()
        pooled = np.sqrt((v[z].var() + v[~z].var()) / 2) or 1
        out[c] = (np.average(v[z], weights=w[z]) - np.average(v[~z], weights=w[~z])) / pooled
    return pd.Series(out)


def analyse(d, label, axes):
    w = overlap_weights(d)
    d = d.assign(w=w)
    balance = pd.DataFrame({"before": smd(d, np.ones(len(d))), "after": smd(d, w)})
    print(f"\n===== {label} =====")
    print("standardised mean differences (|x| < 0.1 is balanced)")
    print(balance.round(3).to_string())
    rows = []
    for ax, (tier, name) in zip(axes, [(None, "all")] + list(enumerate(TIERS))):
        g = d if tier is None else d[d.tier == tier]
        row = {"population": label, "risk_tier": name}
        for z, arm in [(0, "resection"), (1, "transplant")]:
            a = g[g.transplant == z]
            row[f"{arm}_n"] = len(a)
            row[f"{arm}_deaths"] = int(a.os_event.sum())
            row[f"{arm}_ess"] = round(float(a.w.sum() ** 2 / (a.w ** 2).sum()), 1) if len(a) else 0
            if len(a) >= 5:
                km = KaplanMeierFitter().fit(a.os_month, a.os_event, weights=a.w)
                row[f"{arm}_5y_os"] = round(float(km.predict(60)), 3)
                ax.step(km.survival_function_.index, km.survival_function_.iloc[:, 0],
                        where="post", label=f"{arm} (n={len(a)})")
        if min(row["resection_deaths"], row["transplant_deaths"]) >= 5:
            cox = CoxPHFitter().fit(g[["os_month", "os_event", "transplant", "w"]], "os_month",
                                    "os_event", weights_col="w", robust=True)
            s = cox.summary.loc["transplant"]
            row.update(hr_transplant_vs_resection=round(float(s["exp(coef)"]), 3),
                       hr_low=round(float(s["exp(coef) lower 95%"]), 3),
                       hr_high=round(float(s["exp(coef) upper 95%"]), 3))
        rows.append(row)
        ax.set(title=f"{label}: {name} risk", xlim=(0, 180), ylim=(0, 1.02),
               xlabel="months", ylabel="weighted overall survival")
        ax.legend(fontsize=8, loc="lower left")
    return rows, balance


def main():
    d = cohorts()
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    rows, balances = [], []
    for k, (label, sub) in enumerate([("within Milan", d[d.beyond_milan_preop == 0]),
                                      ("all eligible", d)]):
        r, b = analyse(sub.reset_index(drop=True), label, axes[k])
        rows += r
        balances.append(b.assign(population=label))
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "survival_by_tier.csv", index=False)
    pd.concat(balances).to_csv(RESULTS / "balance_smd.csv")
    fig.tight_layout()
    fig.savefig(RESULTS / "survival_by_tier.png", dpi=140)
    print("\n" + table.T.to_string())


if __name__ == "__main__":
    main()
