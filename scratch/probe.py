import sys; sys.path.insert(0,'src')
from data import *
s=load_surgery()
u=s[~s.duplicate&~s.in_imaging]; c=u[u.ntr.notna()]
print(len(s),len(u),len(c),c.ntr.sum())
print(c.block.value_counts().to_dict())
print(c[FULL_FEATURES].isna().mean().round(2).to_dict())
print(c.dfs_month.describe())
print(c.recur.mean(), (c.ntr==1).mean())
print(c[['size_sum','mono','tumor_size']].describe().T)
import numpy as np
from sklearn.metrics import roc_auc_score
y=c.ntr.astype(int)
for col in ['size_sum','mono','tumor_size','log_afp']:
    m=c[col].notna(); print(col, roc_auc_score(y[m],c[col][m]))
# label noise: horizon variants
t=c.dfs_month; ev=c.ntr==1
for h in (12,24,36,60):
    known=(t>=h)|(c.recur==1)
    yh=((ev)&(t<=h)).astype(int)
    print(h, known.sum(), yh[known].sum(), round(yh[known].mean(),3))
print('NTR=0 & no recur & fu<24m:', ((c.ntr==0)&(c.recur==0)&(t<24)).sum(), ' <60:', ((c.ntr==0)&(c.recur==0)&(t<60)).sum())
