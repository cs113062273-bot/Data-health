import sys, io, shutil
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding="utf-8")
from pptx import Presentation
src=r"C:\Users\chinh\Downloads\HCC_LR_vs_LT_課程簡報_20261217.pptx"
dst=r"C:\Users\chinh\Downloads\HCC_LR_vs_LT_課程簡報_20261217_更新.pptx"
p=Presentation(src)
def run_of(slide_no, shape_idx, para_idx, run_idx):
    return p.slides[slide_no-1].shapes[shape_idx].text_frame.paragraphs[para_idx].runs[run_idx]
def rep(slide_no, shape_idx, para_idx, run_idx, old, new):
    r=run_of(slide_no,shape_idx,para_idx,run_idx)
    assert old in r.text, (slide_no, r.text)
    r.text=r.text.replace(old,new)
# fonts
for sn,si,pi in [(15,1,1),(18,21,0),(22,4,1),(22,6,1)]:
    r=p.slides[sn-1].shapes[si].text_frame.paragraphs[pi].runs
    print(sn,si,[ (x.font.size.pt if x.font.size else None) for x in r])
if len(sys.argv)>1 and sys.argv[1]=="apply":
    rep(15,1,1,0,"Milan 內的 C-index 差距","Milan 內、新年代的 C-index 差距")
    r=run_of(18,21,0,1); r.text=r.text+"；不限 Milan 時，NTR 風險的交互作用不顯著（p = 0.37），ALBI 仍顯著（p = 0.001）"
    rep(22,4,1,0,"加進 MVI 預測沒有進步","加進 MVI 預測沒有進步；CT 深度特徵加進 NTR 預測也沒有增益")
    p.save(dst); print("saved")
