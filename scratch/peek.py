import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "C:/Users/chinh/Desktop/Data-health/src/fusion")
import old_score_models as OS
sys.stdout.reconfigure(encoding="utf-8")
d = OS.lr_all()
print(d.columns.tolist())
for c in ["ntr_event","event_type_unknown","recur","death","milan_in","mvi","micro_vi","vascular_invasion"]:
    if c in d: print(c, d[c].value_counts(dropna=False).to_dict())
print(OS.M06.ERA, OS.M06.PS_COVS if hasattr(OS.M06,"PS_COVS") else "")
