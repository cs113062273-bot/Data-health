"""Validation-only replication, resolution test, and model selection."""
import argparse,copy,gc,json,itertools
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import torch
import improve_review_model as m
from train_review_unet import dump,sha

def completed():
    return [json.loads(p.read_text(encoding='utf-8')) for p in sorted((m.STUDY/'runs').glob('*/complete.json'))]

def rank_results(results):return sorted(results,key=lambda r:r['validation']['positive_dice'],reverse=True)

def replicate(args):
    original=[r for r in completed() if r['run'] in [c['name'] for c in m.configurations()]]
    if len(original)<len(m.configurations()):raise ValueError('All planned architecture comparisons must finish first')
    best=rank_results(original)[0];cfg=best['config'].copy()
    for i,seed in enumerate([20261118,20261119],2):
        c=dict(cfg,seed=seed,name=f"{best['run']}_seed{i}",batch_size=2)
        m.fit(c,m.STUDY/'runs'/c['name'],torch.device(args.device),args.epochs)
    c=dict(cfg,seed=20261117,name=f"{best['run']}_384",size=384,batch_size=1)
    m.fit(c,m.STUDY/'runs'/c['name'],torch.device(args.device),args.epochs)
    c=dict(cfg,seed=20261117,name=f"{best['run']}_strict_color",strict_color=True,batch_size=2)
    m.fit(c,m.STUDY/'runs'/c['name'],torch.device(args.device),args.epochs)
    select()

def quick_calibrate(p,y):
    trials=[]
    for t in np.arange(.15,.91,.05):
        s=m.scores(p,y,float(t));trials.append(dict(threshold=round(float(t),2),min_area=0,**{k:s[k] for k in ['positive_dice','all_dice','negative_pixels']}))
    return max(trials,key=lambda s:(s['positive_dice'],-sum(s['negative_pixels'])))

def select():
    results=rank_results(completed());val=m.get_rows('val');ys=m.targets_eval(val);sources=[]
    for r in results:
        tta=r['validation']['tta'];path=m.STUDY/'runs'/r['run'];p=np.load(path/f'val_probs_{tta}.npy').astype(np.float32)
        sources.append(dict(run=r['run'],tta=tta,probabilities=p,checkpoint_sha256=r['checkpoint_sha256']))
    # Include the unchanged v1 model as an eligible control, with its exact original grid.
    from train_review_unet import ReviewUNet,ReviewDataset,predict
    from torch.utils.data import DataLoader
    ck=torch.load(m.DATA/'best_model.pt',map_location='cpu',weights_only=False);model=ReviewUNet(ck['config']['base']);model.load_state_dict(ck['state_dict'])
    p,_=predict(model,DataLoader(ReviewDataset(val,m.DATA,256),batch_size=2),torch.device('cpu'))
    np.save(m.STUDY/'v1_val_probabilities.npy',p.astype(np.float16));sources.append(dict(run='v1_control',tta='none',probabilities=p,checkpoint_sha256=sha(m.DATA/'best_model.pt')))
    del model;gc.collect()
    candidates=[]
    def add(indices,weights,label):
        ps=sum(sources[i]['probabilities']*w for i,w in zip(indices,weights));s=quick_calibrate(ps,ys)
        candidates.append(dict(label=label,indices=list(indices),weights=list(weights),**s))
    for i in range(len(sources)):add([i],[1.],sources[i]['run'])
    top=sorted(range(len(sources)),key=lambda i:candidates[i]['positive_dice'],reverse=True)[:5]
    for i,j in itertools.combinations(top,2):
        for w in [.25,.5,.75]:add([i,j],[w,1-w],f'pair_{i}_{j}_{w}')
    for n in [3,4,5]:add(top[:n],[1/n]*n,f'top_{n}_mean')
    # Component filtering is calibrated for the best three validation candidates only.
    finalists=sorted(candidates,key=lambda s:s['positive_dice'],reverse=True)[:3]
    final=[]
    for c in finalists:
        p=sum(sources[i]['probabilities']*w for i,w in zip(c['indices'],c['weights']))
        calibration,trials=m.calibrate(p,ys);final.append(dict(c,**calibration))
    chosen=max(final,key=lambda s:(s['positive_dice'],-sum(s['negative_pixels']),-len(s['indices'])))
    members=[dict(run=sources[i]['run'],tta=sources[i]['tta'],weight=w,checkpoint_sha256=sources[i]['checkpoint_sha256']) for i,w in zip(chosen['indices'],chosen['weights'])]
    selection=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),members=members,threshold=chosen['threshold'],min_area=chosen['min_area'],
        validation={k:chosen[k] for k in ['positive_dice','all_dice','negative_pixels']},
        policy='All checkpoints, architecture, seed replication, TTA, ensemble weights, threshold, component area selected using original train/val only. No test references loaded by this script.',
        existing_test_limitation='v1 test cases were previously inspected; the final comparison is a retrospective internal comparison.')
    dump(m.STUDY/'validation_candidates.json',candidates);dump(m.STUDY/'validation_finalists.json',final);dump(m.STUDY/'selection_frozen.json',selection)
    p=sum(sources[i]['probabilities']*w for i,w in zip(chosen['indices'],chosen['weights']));np.save(m.STUDY/'selected_val_probabilities.npy',p.astype(np.float32))
    print('FROZEN SELECTION',json.dumps(selection),flush=True)

def main():
    torch.set_num_threads(4);ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda');ap.add_argument('--epochs',type=int,default=130);ap.add_argument('--select-only',action='store_true');args=ap.parse_args()
    select() if args.select_only else replicate(args)

if __name__=='__main__':main()
