import sys, io
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding="utf-8")
from pptx import Presentation
p=Presentation(sys.argv[1])
for i,s in enumerate(p.slides,1):
    print(f"--- slide {i}")
    for sh in s.shapes:
        if sh.has_text_frame:
            t=" | ".join(x.text for x in sh.text_frame.paragraphs if x.text.strip())
            if t: print(" ",t)
        if sh.has_table:
            for r in sh.table.rows: print("  T:", " ; ".join(c.text for c in r.cells))
        if sh.shape_type==13: print("  [picture]")
