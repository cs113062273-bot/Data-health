p='results/best/最佳模型報告.md'; s=open(p,encoding='utf-8').read()
a="那是 58 人的小樣本、且切除組含學長版沒去重複的資料與不同的年代篩選。學長版"
b="那是 58 人的小樣本（只含 2005–2018 年、排除影像組本人）。學長版"
c="我的版本把約 30 位補救性移植混進移植組。"
d="我的版本最多有 32 位補救性移植（48 − 16）可能混進移植組。"
assert a in s and c in s
open(p,'w',encoding='utf-8').write(s.replace(a,b).replace(c,d))
