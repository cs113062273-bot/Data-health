"""Research prototype: CT images + pre-op data -> NTR risk and survival by treatment.

    python predict.py patient.json [image1.jpg image2.jpg ...]

Not for clinical use. It deliberately does NOT recommend a treatment.
patient.json keys (leave out unknown ones; tumour size and number are required):
    age, male (1/0), hbsag (1/0), hcv (1/0), afp, wbc (10^9/L), platelet, nlr, inr,
    albumin, bilirubin, tumor_size (cm), tumor_number, ttv (cm^3)
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
import torch

from data import RESULTS, SHARED_FEATURES, _derived, load_imaging
from train_clinical import prepare
from train_image import crop_body, extract, head, load_images

RAW = ["age", "male", "hbsag", "hcv", "afp", "wbc", "platelet", "nlr", "inr", "albumin",
       "bilirubin", "tumor_size", "tumor_number", "ttv"]
NAMES = ["low", "intermediate", "high"]
ZH = ["低", "中", "高"]
BACKBONE = "convnext_tiny"


def image_head():
    path = RESULTS / "image_head.joblib"
    if path.exists():
        return joblib.load(path)
    d = load_imaging()
    d = d[d.ntr.notna()]
    images, owner = load_images(d.patient_id)
    d = d[d.patient_id.isin(owner)]
    model = head().fit(extract(images, owner, d.patient_id.to_numpy(), BACKBONE),
                       d.ntr.astype(int))
    joblib.dump(model, path)
    return model


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    with open(sys.argv[1], encoding="utf-8") as f:
        given = json.load(f)
    unknown = set(given) - set(RAW)
    if unknown:
        sys.exit(f"不認得的欄位: {sorted(unknown)}")
    if "tumor_size" not in given or "tumor_number" not in given:
        sys.exit("必須提供 tumor_size 和 tumor_number（照片沒有比例尺，量不出大小）")
    d = _derived(pd.DataFrame([{k: given.get(k, np.nan) for k in RAW}], dtype=float))

    bundle = joblib.load(RESULTS / "clinical_shared.joblib")
    risk = bundle["model"].predict_proba(prepare(d, SHARED_FEATURES))[0, 1]
    tier = int(np.digitize(risk, bundle["cutpoints"]))
    within = d.beyond_milan_preop.iloc[0] == 0
    print("*** 研究原型，不可用於臨床決策 ***")
    print(f"術前{'符合' if within else '超出'} Milan 標準")
    print(f"不可移植復發風險（臨床模型）: {risk:.0%}，{ZH[tier]}風險組")

    if len(sys.argv) > 2:
        images = torch.from_numpy(np.stack([crop_body(p) for p in sys.argv[2:]]))
        feats = extract(images, np.zeros(len(images)), [0], BACKBONE)
        score = image_head().predict_proba(feats)[0, 1]
        print(f"影像分數（實驗性，交叉驗證 AUC 約 0.65，不是機率，不併入上面的風險）: {score:.2f}")

    table = pd.read_csv(RESULTS / "survival_by_tier.csv")
    population = "within Milan" if within else "all eligible"
    row = table[(table.population == population) & (table.risk_tier == NAMES[tier])].iloc[0]
    print(f"\n同風險組病人的 5 年整體存活（{'符合 Milan 族群' if within else '全部可比較族群'}，加權後）")
    for arm, label in [("resection", "手術"), ("transplant", "移植")]:
        n, deaths, ess = row[f"{arm}_n"], row[f"{arm}_deaths"], row[f"{arm}_ess"]
        if deaths < 5 or ess < 20:
            print(f"  {label}: 資料不足（{n:.0f} 人，{deaths:.0f} 人死亡）")
        else:
            print(f"  {label}: {row[f'{arm}_5y_os']:.0%}（{n:.0f} 人，{deaths:.0f} 人死亡）")
    hr = row.get("hr_transplant_vs_resection", np.nan)
    if np.isfinite(hr):
        print(f"  移植相對手術 HR {hr:.2f}（95% CI {row.hr_low:.2f}-{row.hr_high:.2f}）"
              + ("，差異不顯著" if row.hr_low <= 1 <= row.hr_high else ""))
    print("以上是不同病人群的觀察結果，不代表這位病人換治療方式就會如此。")
    print("移植檔 OS_code 的方向尚待醫師確認。")


if __name__ == "__main__":
    main()
