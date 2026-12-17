import sys,re
p=sys.argv[1]; s=open(p,encoding='utf-8').read()
s=s.replace('RAW = ROOT / "肝臟移植 去識別化資料.xlsx"','RAW = ROOT / "HCC_transplant_deidentified.xlsx"')
s=s.replace('''    raw.columns = [c.strip() for c in raw.columns]
''','''    raw.columns = [c.strip() for c in raw.columns]
    # NEW FILE (2026-12-16): keep HCC rows; "Initial CT" is called "Initial CT (raw entry)"
    raw = raw[raw["HCC"] == 1].reset_index(drop=True)
    raw["Initial CT"] = raw["Initial CT (raw entry)"]
    raw["OS_code"] = raw["OS_code"].where(raw["OS_code"].notna(), 1 - raw["mortality (舊資料)"])
''')
s=s.replace('df["salvage_lt"] = init_ct.str.contains("切").astype(int)','df["salvage_lt"] = init_ct.str.contains("切").astype(int)\n    df["ct_pre_transplant"] = (raw["CT source"].astype(str).str.startswith("Pre")).astype(int)\n    df["other_cancer"] = raw["cancer type"].astype(str).str.contains(",").astype(int)')
open(p,'w',encoding='utf-8').write(s)
