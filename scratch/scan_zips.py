import sys, zipfile, os
roots = sys.argv[1:]
for root in roots:
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d not in ('node_modules', 'venv', '.venv', '.git', '__pycache__')]
        for f in fn:
            if not f.lower().endswith('.zip'):
                continue
            p = os.path.join(dp, f)
            try:
                names = zipfile.ZipFile(p).namelist()
            except Exception as e:
                print('ERR', p, e); continue
            hit = [n for n in names if n.endswith('index.csv') or '/liver_B/' in n or '/model_pred/' in n]
            top = sorted({n.split('/')[0] for n in names})[:5]
            if hit:
                print('*** MATCH', p, len(names), 'files; top:', top, '; e.g.', hit[:3])
            else:
                print('    no   ', p, len(names), 'files; top:', top)
