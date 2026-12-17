import pandas as pd
f=[p for p in __import__('glob').glob('*.xlsx') if '手術' in p][0]
x=pd.ExcelFile(f); print(x.sheet_names)
d=x.parse('Merged_Data')
print(d.shape)
n=d.notna().mean()
for c in d.columns: print(repr(c), round(n[c],2), d[c].dtype, str(d[c].dropna().iloc[0])[:20] if d[c].notna().any() else '')
