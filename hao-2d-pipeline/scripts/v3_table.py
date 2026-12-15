"""Print a Markdown results table from saved v3 evaluations (eval/<name>/summary.json).

Example
  python scripts/v3_table.py package_model_pred_not_oof unet_r34 segf_b2 segf_b2__unet_mitb2
"""
from __future__ import annotations

import json
import sys

from v3_evaluate import DATA


def main() -> None:
    head = ("| 模型 | 審核切片 Dice（n=170） | 95% CI（病人層級） | 中位數 | Method A（77） | 醫師圈+SAM（93） "
            "| 傳播到其他期別（398） | HD95 中位數（px） | 病灶偵測率 | 每張多餘區塊 | 無腫瘤影像有預測（/18） |")
    print(head)
    print("|" + "---|" * (head.count("|") - 1))
    for name in sys.argv[1:]:
        s = json.loads((DATA / "eval" / name / "summary.json").read_text())
        r, a, c, p = (s[k] for k in ("reviewed_all", "reviewed_methodA_doctor_ticked",
                                     "reviewed_doctor_circle_SAM", "propagated_labeled"))
        neg = s.get("negatives", {}).get("images_with_any_prediction", "—")
        lo, hi = r["dice_patient_ci95"]
        print(f"| {name.replace('__', ' + ')} | **{r['dice_mean']:.3f}** | {lo:.3f}–{hi:.3f} | {r['dice_median']:.3f} "
              f"| {a['dice_mean']:.3f} | {c['dice_mean']:.3f} | {p['dice_mean']:.3f} | {r['hd95_median_px']:.1f} "
              f"| {r['lesion_detection']:.3f} | {s['all_labeled']['fp_components_per_image']:.3f} | {neg} |")


if __name__ == "__main__":
    main()
