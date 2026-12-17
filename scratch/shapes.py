import sys, io
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding="utf-8")
from pptx import Presentation
from pptx.util import Emu
p=Presentation(sys.argv[1])
for n in map(int,sys.argv[2:]):
    s=p.slides[n-1]
    print("--- slide",n)
    for i,sh in enumerate(s.shapes):
        if sh.has_text_frame and sh.text_frame.text.strip():
            print(i,sh.name,round(sh.left/914400,2),round(sh.top/914400,2),round(sh.width/914400,2),round(sh.height/914400,2),[ [r.text for r in para.runs] for para in sh.text_frame.paragraphs])
