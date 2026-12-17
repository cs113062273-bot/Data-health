"""Load and harmonise the three spreadsheets.

The surgery sheet is a merge of sources with DIFFERENT codings.  Three row blocks
were identified empirically (verify with the physician):

    block  rows        sex coding   hepatitis coding  tumour size  WBC      DFS_month if no recurrence
    A      0-1081      0=M, 1=F     1=pos, 2=neg      cm           x10^9/L  follow-up time
    B      1082-1545   0=M, 1=F     1=pos, 0=neg      mm           x10^9/L  follow-up time
    C      1546-       1=M, 2=F     1=pos, 2=neg      cm           /uL      0
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SURGERY_FILE = ROOT / "臨床HCC手術病患 去識別化.xlsx"
IMAGING_FILE = ROOT / "影像病人臨床資料 去辨識化.xlsx"
TRANSPLANT_FILE = ROOT / "肝臟移植 去識別化資料.xlsx"
IMAGE_DIR = ROOT / "raw-data" / "去識別化影像"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

BLOCK_B_START, BLOCK_C_START = 1082, 1546

# Pre-operative variables only. Pathology, blood loss, complications and the
# post-op AFP columns (1mAFP, rAFP) are deliberately never read.
SHARED_FEATURES = [  # available in both the surgery and the transplant sheet
    "age", "male", "hbsag", "hcv", "log_afp", "wbc", "platelet", "nlr", "inr",
    "albumin", "bilirubin", "albi", "tumor_size", "tumor_number", "log_ttv",
    "beyond_milan_preop",
]
FULL_FEATURES = SHARED_FEATURES + ["child_score", "icg_r15", "ast", "alt", "fib4"]

# Used to recognise the same patient across rows / sheets.
FINGERPRINT = [
    "Platelet (×10^9/L)", "PreopAFP", "Pre_TumorA1", "TTV_preOP", "AST", "ALT",
    "Alb", "Bil-T", "ICG_R15_percent", "INR",
]


def num(series):
    """Numeric parse tolerant of '<2', '**3.0', '3,99', blanks, '#REF!'."""
    text = (series.astype(str).str.strip()
            .str.replace("*", "", regex=False)
            .str.replace(",", ".", regex=False))
    below = text.str.startswith("<")
    out = pd.to_numeric(text.str.lstrip("<"), errors="coerce")
    return out.where(~below, out / 2)


def _derived(d):
    d["log_afp"] = np.log10(d["afp"].clip(lower=0.5))
    d["log_ttv"] = np.log10(d["ttv"].where(d["ttv"] > 0))
    d["albi"] = (0.66 * np.log10((d["bilirubin"] * 17.1).clip(lower=1))
                 - 0.085 * (d["albumin"] * 10))
    within = (((d["tumor_number"] == 1) & (d["tumor_size"] <= 5))
              | (d["tumor_number"].between(2, 3) & (d["tumor_size"] <= 3)))
    known = d["tumor_number"].notna() & d["tumor_size"].notna()
    d["beyond_milan_preop"] = np.where(known, (~within).astype(float), np.nan)
    return d


def _features(raw, block):
    """Map the surgery-style columns onto harmonised feature names."""
    d = pd.DataFrame(index=raw.index)
    d["block"] = block
    d["age"] = num(raw["Agen"])
    sex = num(raw["Sex"])
    d["male"] = np.where(block == "C", sex.map({1: 1, 2: 0}), sex.map({0: 1, 1: 0}))
    for name, col in [("hbsag", "HBsAg"), ("hcv", "Anti-HCV")]:
        v = num(raw[col])
        d[name] = np.where(block == "B", v.map({1: 1, 0: 0}), v.map({1: 1, 2: 0}))
    d["afp"] = num(raw["PreopAFP"])
    wbc = num(raw["White blood cell (×109/L)"])
    d["wbc"] = wbc.where(~(wbc > 100), wbc / 1000)
    plt = num(raw["Platelet (×10^9/L)"])
    d["platelet"] = plt.where(plt > 0)
    neut = num(raw["Ratio of Neutrophil (%)"])
    lymph = num(raw["Ratio of Lymphocyte (%)"])
    d["nlr"] = neut / lymph.where(lymph > 1)
    d["inr"] = num(raw["INR"])
    d["albumin"] = num(raw["Alb"])
    d["bilirubin"] = num(raw["Bil-T"])
    d["ast"] = num(raw["AST"])
    d["alt"] = num(raw["ALT"])
    d["icg_r15"] = num(raw["ICG_R15_percent"])
    cps = "Child Pugh score" if "Child Pugh score" in raw else "CTP_score"
    d["child_score"] = num(raw[cps])
    d["fib4"] = d["age"] * d["ast"] / (d["platelet"] * np.sqrt(d["alt"]))

    # Largest dimension over every recorded tumour; block B is in millimetres.
    # The "*3" columns are skipped: in block B they hold segment-like integers.
    wanted = {f"pre_tumor{t}{k}" for t in "abcde" for k in (1, 2)}
    dims = [c for c in raw.columns if c.lower().replace(" ", "") in wanted]
    size = pd.concat([num(raw[c]) for c in dims], axis=1)
    d["tumor_size"] = size.max(axis=1).where(lambda s: s > 0)
    d.loc[block == "B", "tumor_size"] /= 10
    d["tumor_number"] = num(raw["PreOP_number"])
    d["ttv"] = num(raw["TTV_preOP"])
    # Extra pre-op variables (used by src/best only; SHARED/FULL_FEATURES unchanged).
    cols = {c.lower().replace(" ", ""): c for c in raw.columns}
    per_tumor = []
    for t in "abcde":
        pair = [num(raw[cols[k]]) for k in (f"pre_tumor{t}1", f"pre_tumor{t}2") if k in cols]
        if pair:
            per_tumor.append(pd.concat(pair, axis=1).max(axis=1).where(lambda s: s > 0))
    ssum = pd.concat(per_tumor, axis=1).sum(axis=1, min_count=1)
    d["size_sum"] = ssum.where(block != "B", ssum / 10)
    d["mono"] = num(raw["ratio of monocyte"]) if "ratio of monocyte" in raw else np.nan
    return _derived(d)


def _outcomes(raw, d):
    dfs_code = num(raw["DFS_code"])
    rbm = num(raw["RecurBeyondMilan_01"])
    dfs_m = num(raw["DFS_month"])
    os_m = num(raw["OS_month"])
    os_code = num(raw["OS_code"])

    # Primary outcome: recurrence beyond Milan (non-transplantable recurrence).
    ntr = pd.Series(np.nan, index=raw.index)
    ntr[(dfs_code == 0) & (rbm != 1)] = 0          # never recurred
    ntr[(dfs_code == 1) & (rbm == 0)] = 0          # recurred, still within Milan
    ntr[(dfs_code == 1) & (rbm == 1)] = 1          # recurred beyond Milan
    d["ntr"] = ntr                                 # NaN = unknown / inconsistent

    d["recur"] = dfs_code.where(dfs_code.isin([0, 1]))
    censored = (dfs_code == 0) & ~(dfs_m > 0)
    d["dfs_month"] = dfs_m.where(~censored, os_m)
    d["os_event"] = os_code.map({1: 1, 2: 1, 0: 0, 9: 0})  # assumption: 2=death, 9=censored
    d["os_month"] = os_m
    return d


def load_surgery():
    raw = pd.read_excel(SURGERY_FILE, sheet_name="Merged_Data")
    block = np.select([raw.index < BLOCK_B_START, raw.index < BLOCK_C_START],
                      ["A", "B"], default="C")
    d = _outcomes(raw, _features(raw, block))

    fp = pd.DataFrame({c: num(raw[c]) for c in FINGERPRINT + ["DFS_month", "OS_month"]})
    enough = fp[FINGERPRINT].notna().sum(axis=1) >= 8
    d["duplicate"] = fp.duplicated() & enough

    # Rows that are the same patient as one in the imaging cohort.
    img = pd.read_excel(IMAGING_FILE)
    s_fp = fp[FINGERPRINT].to_numpy(float)
    matched = np.zeros(len(raw), bool)
    for row in pd.DataFrame({c: num(img[c]) for c in FINGERPRINT}).to_numpy(float):
        matched |= np.isclose(s_fp, row, rtol=1e-3, atol=1e-6).sum(axis=1) >= 7
    d["in_imaging"] = matched
    return d


def load_imaging():
    raw = pd.read_excel(IMAGING_FILE)
    raw = raw.drop_duplicates("收案號").reset_index(drop=True)
    for col in ["Pre_tumorA2", "Ratio of Neutrophil (%)"]:
        if col not in raw:
            raw[col] = np.nan
    block = np.full(len(raw), "C")
    d = _outcomes(raw, _features(raw, block))
    d["patient_id"] = num(raw["收案號"]).astype(int)
    return d


def load_transplant():
    raw = pd.read_excel(TRANSPLANT_FILE)
    raw = raw[raw["No."].notna()].reset_index(drop=True)
    d = pd.DataFrame(index=raw.index)
    d["age"] = num(raw["age"])
    d["male"] = num(raw["性別"]).map({1: 1, 2: 0})
    d["hbsag"] = num(raw["HBsAg"])
    d["hcv"] = num(raw["Anti-HCV"])
    d["afp"] = num(raw["AFP_preLT"])
    wbc = num(raw["WBC"])
    d["wbc"] = wbc.where(~(wbc > 100), wbc / 1000)
    d["platelet"] = num(raw["Platelets"])
    d["nlr"] = num(raw["N/L"])
    d["inr"] = num(raw["INR"])
    d["albumin"] = num(raw["albumin"])
    d["bilirubin"] = num(raw["Bil. T"])
    d["child_score"] = num(raw["Child pts"])
    lengths = pd.concat([num(raw[f"Tumor{k}{s}"]) for k in (1, 2, 3) for s in "LW"], axis=1)
    d["tumor_size"] = lengths.max(axis=1)
    count = num(raw["CT number"])
    d["tumor_number"] = count.where(count > 0)
    ttv = num(raw["TTV"])
    d["ttv"] = ttv.where(ttv > 0)
    d = _derived(d)

    note = raw["Initial CT"].astype(str)
    d["prior_treatment"] = note.str.contains("切|RFA|TACE")
    op = pd.to_datetime(raw["OP  Date"], errors="coerce")
    last = pd.to_datetime(raw["Last f/u or Expire"], errors="coerce")
    d["os_month"] = (last - op).dt.days / 30
    # ASSUMPTION, opposite to the surgery sheet: here OS_code 1 = ALIVE.
    # (107 of 119 code-1 patients have follow-up in 2026.)  Confirm with physician.
    d["os_event"] = num(raw["OS_code"]).map({0: 1, 1: 0})
    return d
