p="src/fusion/old_score_imaging.py"
s=open(p,encoding="utf-8").read()
a='"| 模型 | AUC（平均 ± SD） | 與只用臨床的差（95% CI） |", "|---|---|---|"]'
b='md.append(f"| {name} | {a:.3f} ± {s:.3f} | {ci} |")'
assert a in s and b in s
s=s.replace(a,'"每次重複各算一次 AUC 取平均；「平均預測 AUC」是 20 次重複的預測先平均再算，差值和 CI 都用這一欄。\\n",\n          "| 模型 | AUC（每次重複平均 ± SD） | 平均預測 AUC | 與只用臨床的差（95% CI） |", "|---|---|---|---|"]')
s=s.replace(b,'md.append(f"| {name} | {a:.3f} ± {s:.3f} | {roc_auc_score(y, probs[name]):.3f} | {ci} |")')
open(p,"w",encoding="utf-8").write(s)
print("ok")
