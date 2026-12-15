"""Per-patient prediction for the imaging cohort: tumour found (branch `hao` masks)
-> NTR risk and tier.  These patients were never used to train the clinical model.
"""
import joblib
import numpy as np
import pandas as pd

from data import RESULTS, load_imaging
from train_clinical import metrics, prepare
from train_tumor import V3


def main():
    d = load_imaging()
    bundle = joblib.load(RESULTS / "clinical_shared.joblib")
    d["risk"] = bundle["model"].predict_proba(prepare(d, bundle["features"]))[:, 1]
    d["tier"] = np.array(["low", "intermediate", "high"])[np.digitize(d.risk, bundle["cutpoints"])]
    seg = pd.read_csv(V3 / "predictions" / "predictions.csv")
    seg = seg.groupby("patient").agg(images=("stem", "size"),
                                     images_with_tumour=("tumour_px", lambda v: int((v > 0).sum())))
    out = d[["patient_id", "risk", "tier", "ntr"]].join(seg, on="patient_id")
    out.rename(columns={"ntr": "actual_ntr"}).to_csv(RESULTS / "cohort_predictions.csv", index=False)

    known = out[out.ntr.notna()]
    print(f"{len(out)} patients; tumour mask found for {(out.images_with_tumour > 0).sum()}")
    print(known.groupby("tier").ntr.agg(["size", "sum", "mean"])
          .reindex(["low", "intermediate", "high"]).round(3))
    print("AUC", round(metrics(known.ntr.astype(int), known.risk)["auc"], 3))


if __name__ == "__main__":
    main()
