"""Shared feature engineering for the NTR model search (pre-operative variables only)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import FULL_FEATURES, SHARED_FEATURES, load_imaging, load_surgery  # noqa: E402

SKEWED = ["wbc", "platelet", "nlr", "bilirubin", "ast", "alt", "icg_r15", "fib4", "tumor_size"]


def base(d, features):
    x = d[features].astype(float).copy()
    for c in SKEWED:
        if c in x:
            x[c] = np.log1p(x[c].clip(lower=0))
    return x


def engineered(d):
    """Clinically motivated transforms of the raw pre-op variables (no outcome information)."""
    x = base(d, FULL_FEATURES)
    size, num, afp = d.tumor_size, d.tumor_number, d.afp
    x["size_x_num"] = np.log1p(size * num)
    x["size_gt3"] = (size > 3).astype(float).where(size.notna())
    x["size_gt5"] = (size > 5).astype(float).where(size.notna())
    x["size_gt10"] = (size > 10).astype(float).where(size.notna())
    x["multi"] = (num > 1).astype(float).where(num.notna())
    x["num_ge4"] = (num >= 4).astype(float).where(num.notna())
    x["afp_gt20"] = (afp > 20).astype(float).where(afp.notna())
    x["afp_gt200"] = (afp > 200).astype(float).where(afp.notna())
    x["afp_gt400"] = (afp > 400).astype(float).where(afp.notna())
    x["afp_x_size"] = d.log_afp * np.log1p(size)
    x["nlr_gt3"] = (d.nlr > 3).astype(float).where(d.nlr.notna())
    x["plt_lt100"] = (d.platelet < 100).astype(float).where(d.platelet.notna())
    x["alb_lt35"] = (d.albumin < 3.5).astype(float).where(d.albumin.notna())
    x["albi_g2plus"] = (d.albi > -2.60).astype(float).where(d.albi.notna())
    x["icg_gt15"] = (d.icg_r15 > 15).astype(float).where(d.icg_r15.notna())
    x["ast_alt"] = np.log((d.ast.clip(lower=1)) / (d.alt.clip(lower=1)))
    x["apri"] = np.log1p(d.ast / 40 / d.platelet.where(d.platelet > 0) * 100)
    x["size_per_ttv"] = np.log1p(size) - d.log_ttv
    x["viral"] = (d.hbsag.fillna(0) + d.hcv.fillna(0)).clip(upper=1)
    x["old_score"] = (3 * (size > 4.5) + 2 * (afp > 100) + 2 * (d.nlr > 2.5)
                      + 2 * (num > 1) + 2 * (d.albumin < 3.5)).astype(float)
    return x.replace([np.inf, -np.inf], np.nan)


def cohort():
    s = load_surgery()
    usable = s[~s.duplicate & ~s.in_imaging]
    c = usable[usable.ntr.notna()].rename_axis('raw_row').reset_index()
    img = load_imaging()
    img = img[img.ntr.notna()].reset_index(drop=True)
    return s, c, img
