p='src/best/feats.py'; s=open(p,encoding='utf-8').read()
s=s.replace("c = usable[usable.ntr.notna()].reset_index(drop=True)","c = usable[usable.ntr.notna()].rename_axis('raw_row').reset_index()")
open(p,'w',encoding='utf-8').write(s)
