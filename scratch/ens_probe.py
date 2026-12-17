import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
d=pd.read_csv('results/best/search_oof.csv'); y=d.pop('y').values
def a(cols): 
    r=np.mean([rankdata(d[c]) for c in cols],0); return roc_auc_score(y,r)
for cols in [['raw|lr_l1_C0.1','raw|lgbm_b'],['raw|lr_l1_C0.1','raw|lgbm_b','raw|xgb_d3','raw|cat_d4'],
             ['raw|lr_l1_C0.1','raw|lgbm_b','eng|lgbm_b','raw|xgb_d3','raw|cat_d4','raw|et'],list(d.columns)]:
    print(len(cols), round(a(cols),4))
