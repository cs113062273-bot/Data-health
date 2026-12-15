import sys, zipfile, os, io
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
SKIP = {'node_modules', 'venv', '.venv', '.git', '__pycache__', 'site-packages', '.tools'}
def sig_names(names):
    return [n for n in names if n.endswith('index.csv') or '/liver_B/' in n or '/model_pred/' in n or 'hcc_masks' in n]
for root in sys.argv[1:]:
    print('## root', root, os.path.isdir(root), flush=True)
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d not in SKIP]
        if 'liver_B' in dn or 'model_pred' in dn:
            print('*** FOLDER MATCH', dp, flush=True)
        for f in fn:
            p = os.path.join(dp, f)
            fl = f.lower()
            try:
                if fl == 'index.csv':
                    head = open(p, encoding='utf-8-sig', errors='replace').readline()
                    if 'used_as_training_label' in head:
                        print('*** INDEX.CSV MATCH', p, flush=True)
                elif fl.endswith('.zip'):
                    names = zipfile.ZipFile(p).namelist()
                    hit = sig_names(names)
                    tag = '*** ZIP MATCH' if hit else '    zip'
                    if hit or 'Apart' not in p:
                        print(tag, p, len(names), sorted({n.split('/')[0] for n in names})[:4], hit[:3], flush=True)
            except Exception as e:
                print('ERR', p, type(e).__name__, e, flush=True)
