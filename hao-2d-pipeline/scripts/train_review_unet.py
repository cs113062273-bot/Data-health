"""Train a 2D tumor-region U-Net from physician review, with patient-held-out evaluation.

Accepted A contours and coarse physician ellipses are different reference types.
No clinical outcomes, liver labels, CT HU, or physical measurements are invented.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, random, time
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def csvwrite(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def readrgb(path):
    return np.array(Image.open(path).convert('RGB'),copy=True)

def clean_color(rgb):
    # Apply identically to all sources: remove colored clinical arrows/boxes/text.
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    mask=((hsv[:,:,1]>65)&(hsv[:,:,2]>65)).astype(np.uint8)*255
    mask=cv2.dilate(mask,np.ones((3,3),np.uint8))
    return cv2.inpaint(rgb,mask,3,cv2.INPAINT_TELEA), int((mask>0).sum())

def contour_reference(path, expected_pct):
    rgb=readrgb(path).astype(np.int16);r,g,b=rgb.transpose(2,0,1)
    red=((r>110)&(r-g>55)&(r-b>55)&(r>1.5*g)&(r>1.5*b))
    red=ndimage.binary_closing(red,structure=np.ones((3,3)))
    lab,n=ndimage.label(red)
    sizes=np.bincount(lab.ravel());good=np.flatnonzero(sizes>=10);good=good[good!=0]
    red=np.isin(lab,good)
    mask=ndimage.binary_fill_holes(red)
    # A closed exported outline must enclose an interior; do not silently use a line.
    if not red.any() or mask.sum()<red.sum()*1.1:
        raise ValueError(f'Cannot recover a closed A contour: {path}')
    pct=float(mask.mean()*100)
    if abs(pct-expected_pct)>max(0.2,expected_pct*.65):
        raise ValueError(f'A contour area disagrees with review metadata: {path}: {pct}, {expected_pct}')
    return mask.astype(np.uint8)*255,pct

def prepare(out, seed):
    out.mkdir(parents=True,exist_ok=True)
    for name in ['images','references','audit']:(out/name).mkdir(exist_ok=True)
    review=ROOT/'review/review';source=ROOT/'output/image_audit/png'
    cases=json.loads((review/'cases.js').read_text(encoding='utf-8').split('=',1)[1].strip().rstrip(';'))
    by={int(c['patient']):c for c in cases}
    answers=list(csv.DictReader((ROOT/'hcc_review_answers.csv').open(encoding='utf-8-sig')))
    assert len({int(r['patient']) for r in answers})==len(answers)
    rows=[];excluded=[]
    for r in answers:
        pid=int(r['patient']);c=by[pid];raws=[]
        if pid in [81,202]:
            excluded.append(dict(patient=pid,reason=r['comment'],answer=r['answer']));continue
        if r['circles']:
            for token in r['circles'].split('|'):
                sl,coords=token.split(':');v=list(map(float,coords.split(',')))
                assert len(v)==4 and all(0<=x<=1 for x in v)
                assert v[2]>0 and v[3]>0 and v[0]+v[2]<=1.001 and v[1]+v[3]<=1.001
                assert int(sl.split('-')[0])==pid
                raws.append((sl,v))
            slices=sorted({s for s,v in raws});kind='physician_coarse_ellipse'
        elif r['answer']=='A':slices=[r['slice_shown']];kind='accepted_A_recovered_contour'
        elif r['answer']=='notumor':slices=[r['slice_shown']];kind='reviewed_negative_slice'
        else:
            excluded.append(dict(patient=pid,reason='No usable spatial reference or explicit negative',answer=r['answer']));continue
        for sl in slices:
            matches=list(source.glob(sl+'_*_p001.png'));assert len(matches)==1,(sl,matches)
            native=matches[0]
            # Same cropped native CT field as the reviewed image, never a square PDF-page preview.
            old=review/'img'/f'{pid}_orig.jpg'
            imagepath=old if c.get('slice')==sl and old.exists() else native
            rgb=readrgb(imagepath);h,w=rgb.shape[:2];nw,nh=Image.open(native).size
            assert abs((w/h)/(nw/nh)-1)<.01,(sl,(w,h),(nw,nh))
            rgb,erased=clean_color(rgb)
            recovered_pct=None
            if kind=='physician_coarse_ellipse':
                yy,xx=np.mgrid[:h,:w];mask=np.zeros((h,w),bool)
                for ss,(x,y,ew,eh) in raws:
                    if ss==sl:mask|=((xx/w-x-ew/2)/(ew/2))**2+((yy/h-y-eh/2)/(eh/2))**2<=1
                mask=mask.astype(np.uint8)*255
            elif kind=='accepted_A_recovered_contour':
                assert c.get('slice')==sl
                mask,recovered_pct=contour_reference(review/'img'/f'{pid}_mask.jpg',c['mask_pct'])
                assert mask.shape==(h,w)
            else:mask=np.zeros((h,w),np.uint8)
            key=f'{pid:03d}_{sl}'
            Image.fromarray(rgb).save(out/'images'/f'{key}.png')
            Image.fromarray(mask).save(out/'references'/f'{key}.png')
            row=dict(key=key,patient=pid,slice=sl,slice_shown_in_csv=r['slice_shown'],reference_type=kind,
                     image=f'images/{key}.png',reference=f'references/{key}.png',source=str(imagepath.relative_to(ROOT)),
                     source_sha256=sha(imagepath),native_source=str(native.relative_to(ROOT)),native_source_sha256=sha(native),
                     reference_sha256=sha(out/'references'/f'{key}.png'),width=w,height=h,
                     positive_pixels=int((mask>0).sum()),reference_area_pct=float((mask>0).mean()*100),
                     recovered_A_area_pct=recovered_pct,review_A_area_pct=c.get('mask_pct') if kind.startswith('accepted') else None,
                     removed_color_pixels=erased,answer=r['answer'],raw_circles=r['circles'],comment=r['comment'])
            rows.append(row)
    # Stratify source type, then assign whole patients, including any corrected extra slices.
    rng=np.random.default_rng(seed)
    for kind in sorted({r['reference_type'] for r in rows}):
        group=sorted({r['patient'] for r in rows if r['reference_type']==kind});rng.shuffle(group)
        ntest=max(1,round(len(group)*.15));nval=max(1,round(len(group)*.15))
        assignments={pid:('test' if i<ntest else ('val' if i<ntest+nval else 'train')) for i,pid in enumerate(group)}
        for r in rows:
            if r['reference_type']==kind:r['split']=assignments[r['patient']]
    sets={s:{r['patient'] for r in rows if r['split']==s} for s in ['train','val','test']}
    assert not sets['train']&sets['val'] and not sets['train']&sets['test'] and not sets['val']&sets['test']
    # Exact decoded-image duplicates across partitions are forbidden.
    hashes=defaultdict(set)
    for r in rows:hashes[sha(out/r['image'])].add(r['split'])
    assert all(len(v)==1 for v in hashes.values()),'Duplicate cleaned images cross splits'
    csvwrite(out/'dataset_manifest.csv',rows);dump(out/'dataset_manifest.json',rows)
    summary=dict(created_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),seed=seed,review_csv_sha256=sha(ROOT/'hcc_review_answers.csv'),
        patients=len({r['patient'] for r in rows}),images=len(rows),counts_by_reference=dict(Counter(r['reference_type'] for r in rows)),
        split_counts=dict(Counter(r['split'] for r in rows)),split_patient_counts={s:len(v) for s,v in sets.items()},excluded=excluded,
        coordinate_interpretation='Normalized ellipse bounding rectangle x,y,width,height in cropped CT field; inferred from CSV value constraints and visual alignment. v5 HTML unavailable; local review HTML is v1.',
        accepted_A_provenance='Recovered enclosed area from old review red outline; matching patient/slice and approximate metadata area checked. Exact v5 Method A identity cannot be cryptographically confirmed.',
        limitations=['Ellipses are coarse tumor regions, not manual pixel boundaries.','Accepted A contours remain approximate and reconstructed from JPEG.','Negative labels apply only to the shown slice.','All data are 2D screenshots; no HU, mm spacing, clinical outcomes or liver reference masks.'],
        no_patient_overlap=True,no_exact_image_overlap=True)
    dump(out/'dataset_audit.json',summary)
    # Full reference contact sheets, labeled by type, to make assumptions reviewable.
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',14)
    for start in range(0,len(rows),24):
        subset=rows[start:start+24];sheet=Image.new('RGB',(1200,math.ceil(len(subset)/4)*255),'#111820');dr=ImageDraw.Draw(sheet)
        for i,r in enumerate(subset):
            rgb=readrgb(out/r['image']);mask=np.asarray(Image.open(out/r['reference']))>0
            rgb[mask]=(.65*rgb[mask]+.35*np.array([255,190,0])).astype(np.uint8)
            tile=Image.fromarray(rgb);tile.thumbnail((290,218));x=(i%4)*300;y=(i//4)*255
            sheet.paste(tile,(x+(300-tile.width)//2,y+30));dr.text((x+5,y+3),f"{r['slice']} | {r['split']} | {'ellipse' if 'ellipse' in r['reference_type'] else ('A' if 'accepted' in r['reference_type'] else 'negative')}",font=font,fill='white')
        sheet.save(out/'audit'/f'references_{start//24+1:02d}.jpg',quality=90)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    return rows

def tensorize(path,size):
    gray=np.asarray(Image.open(path).convert('L'));h,w=gray.shape;side=max(h,w);top=(side-h)//2;left=(side-w)//2
    square=np.zeros((side,side),np.uint8);square[top:top+h,left:left+w]=gray
    return cv2.resize(square,(size,size),interpolation=cv2.INTER_AREA).astype(np.float32)/255.,dict(height=h,width=w,side=side,top=top,left=left)

class ReviewDataset(Dataset):
    def __init__(self,rows,out,size,augment=False):
        self.rows=rows;self.augment=augment;self.data=[]
        for r in rows:
            x,g=tensorize(out/r['image'],size);m=np.asarray(Image.open(out/r['reference']))
            sq=np.zeros((g['side'],g['side']),np.uint8);sq[g['top']:g['top']+g['height'],g['left']:g['left']+g['width']]=m
            y=(cv2.resize(sq,(size,size),interpolation=cv2.INTER_NEAREST)>0).astype(np.float32)
            self.data.append((x,y,.6 if 'ellipse' in r['reference_type'] else 1.))
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        x,y,w=self.data[i];x=x.copy();y=y.copy()
        if self.augment:
            s=x.shape[0];mat=cv2.getRotationMatrix2D((s/2,s/2),random.uniform(-12,12),random.uniform(.92,1.08));mat[:,2]+=np.random.uniform(-.045,.045,2)*s
            x=cv2.warpAffine(x,mat,(s,s),flags=cv2.INTER_LINEAR);y=cv2.warpAffine(y,mat,(s,s),flags=cv2.INTER_NEAREST)
            x=np.clip(x*random.uniform(.85,1.15)+random.uniform(-.04,.04),0,1)
            x=np.power(x,random.uniform(.85,1.15))
        return torch.from_numpy(x.copy())[None],torch.from_numpy(y.copy())[None],torch.tensor(w)

class Block(nn.Sequential):
    def __init__(self,a,b):
        super().__init__(nn.Conv2d(a,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.SiLU(),nn.Conv2d(b,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.SiLU())

class ReviewUNet(nn.Module):
    def __init__(self,base=12):
        super().__init__();self.enc=nn.ModuleList([Block(1,base),Block(base,base*2),Block(base*2,base*4),Block(base*4,base*8)])
        self.mid=Block(base*8,base*16);self.dec=nn.ModuleList([Block(base*24,base*8),Block(base*12,base*4),Block(base*6,base*2),Block(base*3,base)])
        self.head=nn.Conv2d(base,1,1)
    def forward(self,x):
        skips=[]
        for enc in self.enc:x=enc(x);skips.append(x);x=nn.functional.max_pool2d(x,2)
        x=self.mid(x)
        for dec,skip in zip(self.dec,reversed(skips)):
            x=nn.functional.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False);x=dec(torch.cat([x,skip],1))
        return self.head(x)

def loss_fn(logits,y,w):
    # Pixel imbalance handled within each image; negative slices retain BCE loss.
    bce=nn.functional.binary_cross_entropy_with_logits(logits,y,reduction='none',pos_weight=torch.tensor(5.,device=y.device)).mean((1,2,3))
    p=logits.sigmoid();inter=(p*y).sum((1,2,3));den=(p+y).sum((1,2,3))
    dice=1-(2*inter+1)/(den+1);positive=y.sum((1,2,3))>0
    per=.5*bce+.5*dice*positive
    return (per*w).sum()/w.sum()

@torch.inference_mode()
def predict(model,loader,device):
    model.eval();ps=[];ys=[]
    for x,y,w in loader:
        with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):p=model(x.to(device)).sigmoid()
        ps.extend(p.float().cpu().numpy()[:,0]);ys.extend(y.numpy()[:,0])
    return np.array(ps),np.array(ys)

def metric_rows(ps,ys,rows,threshold):
    out=[]
    for p,y,r in zip(ps,ys,rows):
        a=p>=threshold;b=y>0;inter=int((a&b).sum());pa=int(a.sum());ga=int(b.sum());union=int((a|b).sum())
        out.append(dict(patient=r['patient'],slice=r['slice'],reference_type=r['reference_type'],split=r['split'],
            dice=2*inter/(pa+ga) if pa+ga else 1.,iou=inter/union if union else 1.,reference_pixels_256=ga,
            predicted_pixels_256=pa,pixel_recall=inter/ga if ga else None,pixel_precision=inter/pa if pa else None))
    return out

def aggregate(rows):
    pos=[r for r in rows if r['reference_pixels_256']>0];neg=[r for r in rows if r['reference_pixels_256']==0]
    result=dict(images=len(rows),positive_images=len(pos),negative_images=len(neg),
        positive_macro_dice=float(np.mean([r['dice'] for r in pos])) if pos else None,
        positive_macro_iou=float(np.mean([r['iou'] for r in pos])) if pos else None,
        all_image_macro_dice=float(np.mean([r['dice'] for r in rows])),
        negative_predicted_pixels=[r['predicted_pixels_256'] for r in neg])
    result['by_reference']={k:dict(n=len(rr),mean_dice=float(np.mean([r['dice'] for r in rr]))) for k in sorted({r['reference_type'] for r in rows}) if (rr:=[r for r in rows if r['reference_type']==k])}
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=ROOT/'output/physician_review_unet_v1');ap.add_argument('--epochs',type=int,default=50)
    ap.add_argument('--size',type=int,default=256);ap.add_argument('--batch-size',type=int,default=2);ap.add_argument('--base',type=int,default=12)
    ap.add_argument('--seed',type=int,default=20261116);ap.add_argument('--prepare-only',action='store_true');ap.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    args=ap.parse_args();out=args.output.resolve()
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    rows=prepare(out,args.seed)
    if args.prepare_only:return
    if (out/'training_complete.json').exists():raise RuntimeError('Completed run already exists; use a new output path')
    dev=torch.device(args.device);model=ReviewUNet(args.base).to(dev)
    split={s:[r for r in rows if r['split']==s] for s in ['train','val','test']}
    datasets={s:ReviewDataset(rr,out,args.size,s=='train') for s,rr in split.items()}
    loaders={s:DataLoader(ds,batch_size=args.batch_size,shuffle=s=='train',num_workers=0) for s,ds in datasets.items()}
    config=dict(architecture='ReviewUNet',base=args.base,size=args.size,epochs=args.epochs,batch_size=args.batch_size,seed=args.seed,
        device=str(dev),torch_version=torch.__version__,gpu=torch.cuda.get_device_name() if dev.type=='cuda' else None,
        parameters=sum(p.numel() for p in model.parameters()),optimizer='AdamW',learning_rate=.001,weight_decay=.0001,
        augmentation='affine +/-12deg, scale .92-1.08, translation +/-4.5%, brightness/contrast/gamma; train only',
        preprocessing='identical color annotation inpainting; grayscale /255; center square zero padding; resize; no cohort-derived statistics',
        reference_weights={'physician_coarse_ellipse':.6,'accepted_A_recovered_contour':1.,'reviewed_negative_slice':1.},
        selection='epoch by validation positive macro Dice at threshold .5; then threshold chosen only on validation; test once after selection',
        clinical_outcome_model=False,liver_segmentation_trained=False,script_sha256=sha(__file__))
    dump(out/'config.json',config);optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=args.epochs,eta_min=.00002)
    scaler=torch.amp.GradScaler('cuda',enabled=dev.type=='cuda');history=[];best=-1.;started=time.monotonic()
    for epoch in range(1,args.epochs+1):
        model.train();losses=[];optim.zero_grad(set_to_none=True)
        for step,(x,y,w) in enumerate(loaders['train']):
            x,y,w=x.to(dev),y.to(dev),w.to(dev)
            # Four microbatches per optimizer step; scale final partial group correctly.
            group_size=min(4,len(loaders['train'])-(step//4)*4)
            with torch.autocast(device_type=dev.type,enabled=dev.type=='cuda'):loss=loss_fn(model(x),y,w)
            scaler.scale(loss/group_size).backward();losses.append(float(loss.detach()))
            if (step+1)%4==0 or step+1==len(loaders['train']):
                scaler.unscale_(optim);nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(optim);scaler.update();optim.zero_grad(set_to_none=True)
        ps,ys=predict(model,loaders['val'],dev);metrics=aggregate(metric_rows(ps,ys,split['val'],.5));score=metrics['positive_macro_dice']
        h=dict(epoch=epoch,train_loss=float(np.mean(losses)),val_positive_macro_dice=score,val_positive_macro_iou=metrics['positive_macro_iou'],lr=optim.param_groups[0]['lr'],elapsed_seconds=time.monotonic()-started)
        history.append(h);csvwrite(out/'history.csv',history);scheduler.step()
        state=dict(state_dict=model.state_dict(),config=config,epoch=epoch,validation=metrics,threshold=.5)
        if score>best:best=score;torch.save(state,out/'best_model.pt')
        torch.save(dict(**state,optimizer=optim.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if dev.type=='cuda' else []),out/'last_checkpoint.pt')
        dump(out/'progress.json',dict(**h,best_val_positive_macro_dice=best,status='training'))
        print(json.dumps(h),flush=True)
    ck=torch.load(out/'best_model.pt',map_location=dev,weights_only=False);model.load_state_dict(ck['state_dict'])
    ps,ys=predict(model,loaders['val'],dev);trials=[]
    for threshold in np.arange(.15,.76,.05):
        mm=aggregate(metric_rows(ps,ys,split['val'],float(threshold)));trials.append(dict(threshold=round(float(threshold),2),val_dice=mm['positive_macro_dice']))
    threshold=max(trials,key=lambda t:(t['val_dice'],-abs(t['threshold']-.5)))['threshold'];ck['threshold']=threshold
    ck['validation_threshold_search']=trials;torch.save(ck,out/'best_model.pt');dump(out/'threshold_selection.json',trials)
    final={};allmetrics=[]
    for s in ['val','test']:
        ps,ys=predict(model,loaders[s],dev);mm=metric_rows(ps,ys,split[s],threshold);allmetrics.extend(mm);final[s]=aggregate(mm)
        pred_dir=out/f'{s}_predictions';pred_dir.mkdir(exist_ok=True)
        for p,y,r in zip(ps,ys,split[s]):
            _,g=tensorize(out/r['image'],args.size)
            native=cv2.resize(p,(g['side'],g['side']),interpolation=cv2.INTER_LINEAR)[g['top']:g['top']+g['height'],g['left']:g['left']+g['width']]
            mask=(native>=threshold).astype(np.uint8)*255;Image.fromarray(mask).save(pred_dir/f"{r['key']}_mask.png")
            np.save(pred_dir/f"{r['key']}_probability.npy",native.astype(np.float16))
            rgb=readrgb(out/r['image']);ref=np.asarray(Image.open(out/r['reference']))>0
            overlay=rgb.copy();overlay[mask>0]=(.55*overlay[mask>0]+.45*np.array([255,70,70])).astype(np.uint8)
            reference=rgb.copy();reference[ref]=(.6*reference[ref]+.4*np.array([255,195,0])).astype(np.uint8)
            panel=Image.new('RGB',(1050,400),'#101820');dr=ImageDraw.Draw(panel)
            for k,(a,label) in enumerate([(rgb,'Input'),(reference,'Reference: '+r['reference_type']),(overlay,'Prediction (red)')]):
                im=Image.fromarray(a);im.thumbnail((340,330));panel.paste(im,(k*350+(350-im.width)//2,50));dr.text((k*350+8,25),label,fill='white')
            dr.text((8,5),f"{r['slice']} | {s} | coarse-region experiment",fill='white');panel.save(pred_dir/f"{r['key']}_comparison.jpg",quality=92)
    csvwrite(out/'heldout_metrics.csv',allmetrics)
    # Spatial prior baseline uses training references only, threshold tuned on validation only.
    prior=np.mean([v[1] for v in datasets['train'].data],axis=0)
    thresholds=np.arange(.01,.51,.01)
    prior_thr=max(thresholds,key=lambda t:aggregate(metric_rows(np.repeat(prior[None],len(split['val']),axis=0),np.array([v[1] for v in datasets['val'].data]),split['val'],float(t)))['positive_macro_dice'])
    baseline=aggregate(metric_rows(np.repeat(prior[None],len(split['test']),axis=0),np.array([v[1] for v in datasets['test'].data]),split['test'],float(prior_thr)))
    final.update(best_epoch=ck['epoch'],threshold=threshold,epochs_run=args.epochs,elapsed_seconds=time.monotonic()-started,
        train_only_spatial_prior_test=baseline,prior_threshold=float(prior_thr),
        metrics_domain=f'{args.size}x{args.size} padded model grid',
        interpretation='Agreement with coarse/reconstructed references, not clinical pixel-boundary accuracy. Test positive macro Dice excludes explicitly negative slices; negative false-positive areas reported separately.',
        model_sha256=sha(out/'best_model.pt'))
    dump(out/'metrics.json',final);dump(out/'training_complete.json',dict(status='complete',finished_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),**final))
    dump(out/'progress.json',dict(status='complete',best_epoch=ck['epoch'],threshold=threshold))
    print('COMPLETE '+json.dumps(final),flush=True)

if __name__=='__main__':main()
