"""Train/validate improved models without opening test references until finalization.

All geometry, contrast maps, and test-time transforms are image-derived. Never
use a physician box, ellipse, mask, or label to crop an inference image.
"""
from __future__ import annotations
import argparse,copy,csv,gc,json,math,random,time,hashlib
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from torchvision.models import resnet18,efficientnet_b0
from torch.utils.checkpoint import checkpoint
from train_review_unet import ROOT,ReviewUNet,Block,readrgb,sha,dump,csvwrite

DATA=ROOT/'output/physician_review_unet_v1'
STUDY=ROOT/'output/physician_review_improvement_v2'
WEIGHTS=ROOT/'models/pretrained/resnet18-f37072fd.pth'
EFFICIENT_WEIGHTS=ROOT/'models/pretrained/efficientnet_b0_rwightman-7f5810bc.pth'
SOURCE_AT_IMPORT=Path(__file__).read_text(encoding='utf-8')

def get_rows(split=None):
    rows=json.loads((DATA/'dataset_manifest.json').read_text(encoding='utf-8'))
    return [r for r in rows if r['split']==split] if split else rows

def geometry(rgb,size,body_crop=True,strict_color=False):
    if strict_color:
        hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
        marks=((hsv[:,:,1]>30)&(hsv[:,:,2]>45)).astype(np.uint8)*255
        marks=cv2.dilate(marks,np.ones((5,5),np.uint8));rgb=cv2.inpaint(rgb,marks,4,cv2.INPAINT_TELEA)
    gray=np.asarray(Image.fromarray(rgb).convert('L'));h,w=gray.shape
    x0,y0,x1,y1=0,0,w,h
    if body_crop:
        fg=cv2.GaussianBlur(gray,(11,11),0)>18
        labs,n=ndimage.label(fg)
        if n:
            counts=np.bincount(labs.ravel());counts[0]=0;yy,xx=np.where(labs==counts.argmax())
            if len(xx)>.12*h*w:
                mx,my=round(w*.035),round(h*.035)
                x0=max(0,int(xx.min())-mx);x1=min(w,int(xx.max())+1+mx)
                y0=max(0,int(yy.min())-my);y1=min(h,int(yy.max())+1+my)
    crop=gray[y0:y1,x0:x1];ch,cw=crop.shape;side=max(ch,cw);top=(side-ch)//2;left=(side-cw)//2
    sq=np.zeros((side,side),np.uint8);sq[top:top+ch,left:left+cw]=crop
    x=cv2.resize(sq,(size,size),interpolation=cv2.INTER_AREA)
    clahe=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(x)
    maps=np.stack([x,clahe,x]).astype(np.float32)/255.
    return maps,dict(height=h,width=w,x0=x0,y0=y0,x1=x1,y1=y1,crop_height=ch,crop_width=cw,side=side,top=top,left=left,size=size)

def map_mask(mask,g,size):
    crop=mask[g['y0']:g['y1'],g['x0']:g['x1']];sq=np.zeros((g['side'],g['side']),np.uint8)
    sq[g['top']:g['top']+g['crop_height'],g['left']:g['left']+g['crop_width']]=crop
    return (cv2.resize(sq,(size,size),interpolation=cv2.INTER_NEAREST)>0).astype(np.float32)

def to_native(p,g):
    sq=cv2.resize(p,(g['side'],g['side']),interpolation=cv2.INTER_LINEAR)
    crop=sq[g['top']:g['top']+g['crop_height'],g['left']:g['left']+g['crop_width']]
    result=np.zeros((g['height'],g['width']),np.float32);result[g['y0']:g['y1'],g['x0']:g['x1']]=crop
    return result

def evaluation_grid(native,size=256):
    h,w=native.shape;side=max(h,w);sq=np.zeros((side,side),np.float32);y=(side-h)//2;x=(side-w)//2;sq[y:y+h,x:x+w]=native
    return cv2.resize(sq,(size,size),interpolation=cv2.INTER_LINEAR)

class ImprovedDataset(Dataset):
    def __init__(self,rows,cfg,augment=False):
        self.rows=rows;self.augment=augment;self.cfg=cfg;self.data=[];self.geometries=[]
        for r in rows:
            x,g=geometry(readrgb(DATA/r['image']),cfg['size'],cfg['body_crop'],cfg.get('strict_color',False))
            y=map_mask(np.asarray(Image.open(DATA/r['reference'])),g,cfg['size'])
            self.data.append((x,y,cfg['ellipse_weight'] if 'ellipse' in r['reference_type'] else 1.));self.geometries.append(g)
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        x,y,w=self.data[i];x=x.copy();y=y.copy()
        if self.augment:
            s=x.shape[-1];mat=cv2.getRotationMatrix2D((s/2,s/2),random.uniform(-15,15),random.uniform(.85,1.15))
            mat[:,2]+=np.random.uniform(-.05,.05,2)*s
            x=cv2.warpAffine(x.transpose(1,2,0),mat,(s,s),flags=cv2.INTER_LINEAR).transpose(2,0,1)
            y=cv2.warpAffine(y,mat,(s,s),flags=cv2.INTER_NEAREST)
            if random.random()<.5:x=x[:,:,::-1];y=y[:,::-1]
            gain=random.uniform(.85,1.15);bias=random.uniform(-.04,.04);gamma=random.uniform(.8,1.25)
            x=np.power(np.clip(x*gain+bias,0,1),gamma)
            if random.random()<.25:x=np.clip(x+np.random.normal(0,random.uniform(.002,.012),x.shape).astype(np.float32),0,1)
        if not self.cfg['contrast']:x=x[[0,0,0]]
        return torch.from_numpy(x.copy()).float(),torch.from_numpy(y.copy())[None],torch.tensor(w)

class ResnetUNet(nn.Module):
    def __init__(self,pretrained=False):
        super().__init__();enc=resnet18(weights=None)
        if pretrained:enc.load_state_dict(torch.load(WEIGHTS,map_location='cpu',weights_only=True))
        self.stem=nn.Sequential(enc.conv1,enc.bn1,enc.relu);self.pool=enc.maxpool
        self.layers=nn.ModuleList([enc.layer1,enc.layer2,enc.layer3,enc.layer4])
        self.dec=nn.ModuleList([Block(512+256,128),Block(128+128,64),Block(64+64,32),Block(32+64,24)])
        self.last=Block(24,16);self.head=nn.Conv2d(16,1,1)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None]);self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])
    def train(self,mode=True):
        super().train(mode)
        # Batch=1/2 cannot reliably estimate BN statistics. Preserve pretrained BN.
        for m in self.modules():
            if isinstance(m,nn.BatchNorm2d):m.eval()
        return self
    def forward(self,x):
        size=x.shape[-2:];x=(x-self.mean)/self.std;s0=self.stem(x);x=self.pool(s0);skips=[s0]
        for layer in self.layers:
            x=checkpoint(layer,x,use_reentrant=False) if self.training else layer(x)
            skips.append(x)
        x=skips.pop()
        for dec,skip in zip(self.dec,reversed(skips)):
            x=nn.functional.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False);x=dec(torch.cat([x,skip],1))
        x=nn.functional.interpolate(x,size=size,mode='bilinear',align_corners=False)
        return self.head(self.last(x))

class Scratch(nn.Module):
    def __init__(self,base=16):super().__init__();self.unet=ReviewUNet(base)
    def forward(self,x):return self.unet(x[:,0:1])

class EfficientUNet(ResnetUNet):
    def __init__(self,pretrained=False):
        nn.Module.__init__(self);enc=efficientnet_b0(weights=None)
        if pretrained:enc.load_state_dict(torch.load(EFFICIENT_WEIGHTS,map_location='cpu',weights_only=True))
        self.blocks=enc.features;self.reduce=nn.Sequential(nn.Conv2d(1280,256,1,bias=False),nn.GroupNorm(8,256),nn.SiLU())
        self.dec=nn.ModuleList([Block(256+112,128),Block(128+40,64),Block(64+24,32),Block(32+16,24)])
        self.last=Block(24,16);self.head=nn.Conv2d(16,1,1)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None]);self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])
    def forward(self,x):
        size=x.shape[-2:];x=(x-self.mean)/self.std;skips=[]
        for i,block in enumerate(self.blocks):
            x=checkpoint(block,x,use_reentrant=False) if self.training else block(x)
            if i in [1,2,3,5]:skips.append(x)
        x=self.reduce(x)
        for dec,skip in zip(self.dec,reversed(skips)):
            x=nn.functional.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False);x=dec(torch.cat([x,skip],1))
        x=nn.functional.interpolate(x,size=size,mode='bilinear',align_corners=False);return self.head(self.last(x))

def build(cfg,initialize=False):
    if cfg['architecture']=='resnet18':return ResnetUNet(initialize)
    if cfg['architecture']=='efficientnet_b0':return EfficientUNet(initialize)
    return Scratch(cfg.get('base',16))

def optimizer_groups(model,cfg):
    if cfg['architecture']=='scratch':return [dict(params=model.parameters(),lr=cfg['lr'])]
    modules=[model.blocks] if cfg['architecture']=='efficientnet_b0' else [model.stem,model.layers]
    ids={id(p) for mod in modules for p in mod.parameters()}
    return [dict(params=[p for p in model.parameters() if id(p) in ids],lr=cfg['lr']*.2),dict(params=[p for p in model.parameters() if id(p) not in ids],lr=cfg['lr'])]

def loss_fn(logits,y,w,cfg):
    bce=nn.functional.binary_cross_entropy_with_logits(logits,y,reduction='none',pos_weight=torch.tensor(cfg['positive_weight'],device=y.device)).mean((1,2,3))
    p=logits.sigmoid();tp=(p*y).sum((1,2,3));fp=(p*(1-y)).sum((1,2,3));fn=((1-p)*y).sum((1,2,3));pos=y.sum((1,2,3))>0
    if cfg['loss']=='tversky':region=(1-(tp+1)/(tp+.4*fp+.6*fn+1)).clamp_min(1e-6).pow(.75)
    else:region=1-(2*tp+1)/(2*tp+fp+fn+1)
    per=.35*bce+.65*region*pos
    return (per*w).sum()/w.sum()

@torch.inference_mode()
def probs(model,ds,device,tta='none'):
    model.eval();result=[]
    for x,y,w in DataLoader(ds,batch_size=1,num_workers=0):
        x=x.to(device);p=0.;n=0
        for scale in ([1.,.8] if tta=='multiscale' else [1.]):
            v=nn.functional.interpolate(x,scale_factor=scale,mode='bilinear',align_corners=False) if scale!=1 else x
            for flip in ([False,True] if tta!='none' else [False]):
                vv=torch.flip(v,[-1]) if flip else v
                with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):z=model(vv).sigmoid().float()
                if flip:z=torch.flip(z,[-1])
                if z.shape[-2:]!=x.shape[-2:]:z=nn.functional.interpolate(z,size=x.shape[-2:],mode='bilinear',align_corners=False)
                p=p+z;n+=1
        result.append((p/n)[0,0].cpu().numpy())
    return np.array(result)

def to_eval(ps,ds):return np.array([evaluation_grid(to_native(p,g)) for p,g in zip(ps,ds.geometries)])

def targets_eval(rows):
    # Exact original v1 reference rasterization, to make comparisons fair.
    from train_review_unet import ReviewDataset
    return np.array([v[1] for v in ReviewDataset(rows,DATA,256).data])

def scores(ps,ys,threshold,min_area=0):
    preds=[]
    for p in ps:
        a=p>=threshold
        if min_area:
            lab,n=ndimage.label(a);count=np.bincount(lab.ravel());count[0]=0;a=np.isin(lab,np.flatnonzero(count>=min_area))
        preds.append(a)
    a=np.array(preds);b=ys>0;inter=(a&b).sum((1,2));pa=a.sum((1,2));ga=b.sum((1,2));pos=ga>0
    dice=np.divide(2*inter,pa+ga,out=np.ones(len(ps),float),where=(pa+ga)>0)
    iou=np.divide(inter,pa+ga-inter,out=np.ones(len(ps),float),where=(pa+ga-inter)>0)
    return dict(positive_dice=float(dice[pos].mean()),all_dice=float(dice.mean()),positive_iou=float(iou[pos].mean()),
        negative_pixels=pa[~pos].tolist(),per_image_dice=dice.tolist(),per_image_iou=iou.tolist(),predicted_pixels=pa.tolist())

def calibrate(ps,ys):
    trials=[]
    for area in [0,4,12,24]:
        for threshold in np.arange(.15,.91,.05):
            s=scores(ps,ys,float(threshold),area)
            trials.append(dict(threshold=round(float(threshold),2),min_area=area,positive_dice=s['positive_dice'],all_dice=s['all_dice'],negative_pixels=s['negative_pixels']))
    # Primary objective fixed before test access. Positive images include FP penalties.
    best=max(trials,key=lambda v:(v['positive_dice'],-sum(v['negative_pixels']),-v['min_area'],-abs(v['threshold']-.5)))
    return best,trials

def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)

def worker_init(worker_id):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)

def fit(cfg,out,device,epochs=130):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():print('SKIP',out.name,flush=True);return json.loads((out/'complete.json').read_text())
    seed_all(cfg['seed']);train=get_rows('train');val=get_rows('val')
    assert not {r['patient'] for r in train}&{r['patient'] for r in val}
    ds=ImprovedDataset(train,cfg,True);vd=ImprovedDataset(val,cfg);ys=targets_eval(val)
    model=build(cfg,True).to(device);model.train()
    params=optimizer_groups(model,cfg)
    optimizer=torch.optim.AdamW(params,weight_decay=.0001);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.000003)
    scaler=torch.amp.GradScaler('cuda',enabled=False)
    loader=DataLoader(ds,batch_size=cfg['batch_size'],shuffle=True,num_workers=2,persistent_workers=True,pin_memory=True,worker_init_fn=worker_init)
    pretrained_path=WEIGHTS if cfg['architecture']=='resnet18' else (EFFICIENT_WEIGHTS if cfg['architecture']=='efficientnet_b0' else None)
    cfg=dict(cfg,epochs=epochs,training_workers=2,precision='bfloat16 autocast; FP32 parameters and loss; no gradient scaling',parameters=sum(p.numel() for p in model.parameters()),pretrained_sha256=sha(pretrained_path) if pretrained_path else None,
        script_sha256=hashlib.sha256(SOURCE_AT_IMPORT.encode('utf-8')).hexdigest(),selection='validation positive macro Dice averaged over thresholds .3,.5,.7; all data on original 256 grid; test not loaded')
    (out/'training_source.py').write_text(SOURCE_AT_IMPORT,encoding='utf-8')
    dump(out/'config.json',cfg);history=[];best=-1.;best_epoch=0;started=time.monotonic()
    for epoch in range(1,epochs+1):
        model.train();losses=[];optimizer.zero_grad(set_to_none=True)
        accum=max(1,8//cfg['batch_size'])
        for step,(x,y,w) in enumerate(loader):
            x,y,w=x.to(device),y.to(device),w.to(device);group=min(accum,len(loader)-(step//accum)*accum)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):logits=model(x)
            loss=loss_fn(logits.float(),y,w,cfg)
            if not torch.isfinite(loss):raise FloatingPointError(f'Non-finite loss at epoch={epoch}, step={step}; run rejected')
            scaler.scale(loss/group).backward();losses.append(float(loss.detach()))
            if (step+1)%accum==0 or step+1==len(loader):
                scaler.unscale_(optimizer);nn.utils.clip_grad_norm_(model.parameters(),3,error_if_nonfinite=True);scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        h=dict(epoch=epoch,loss=float(np.mean(losses)),elapsed_seconds=time.monotonic()-started)
        if epoch==1 or epoch%5==0 or epoch==epochs:
            ps=to_eval(probs(model,vd,device),vd)
            ss=[scores(ps,ys,t)['positive_dice'] for t in [.3,.5,.7]];score=float(np.mean(ss))
            h.update(val_dice_at_03=ss[0],val_dice_at_05=ss[1],val_dice_at_07=ss[2],selection_score=score)
            if score>best:
                best=score;best_epoch=epoch
                torch.save(dict(state_dict=model.state_dict(),config=cfg,epoch=epoch,selection_score=score),out/'best.pt')
            print(out.name,json.dumps(h),flush=True)
        history.append(h)
        # Rows with validation-only columns remain rectangular.
        fields=['epoch','loss','elapsed_seconds','val_dice_at_03','val_dice_at_05','val_dice_at_07','selection_score']
        csvwrite(out/'history.csv',[{k:r.get(k) for k in fields} for r in history]);dump(out/'progress.json',dict(**h,best_epoch=best_epoch,best_score=best))
        if epoch>=70 and epoch-best_epoch>=40:break
    ck=torch.load(out/'best.pt',map_location=device,weights_only=False);model.load_state_dict(ck['state_dict']);choices=[]
    for tta in ['none','mirror','multiscale']:
        p=to_eval(probs(model,vd,device,tta),vd);np.save(out/f'val_probs_{tta}.npy',p.astype(np.float16));choice,trials=calibrate(p,ys)
        choices.append(dict(tta=tta,**choice));dump(out/f'calibration_{tta}.json',trials)
    choice=max(choices,key=lambda v:(v['positive_dice'],-sum(v['negative_pixels']),v['tta']=='none'))
    result=dict(run=out.name,config=cfg,best_epoch=ck['epoch'],epochs_run=epoch,validation=choice,validation_options=choices,elapsed_seconds=time.monotonic()-started,checkpoint_sha256=sha(out/'best.pt'))
    dump(out/'complete.json',result);print('RUN COMPLETE',json.dumps(result),flush=True)
    del optimizer,scaler,model,ds,vd;gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    return result

def configurations():
    base=dict(size=320,body_crop=True,contrast=True,ellipse_weight=1.,loss='dice',positive_weight=2.,lr=.001,seed=20261117,batch_size=1)
    return [
        dict(base,name='scratch320_long',architecture='scratch',base=16,contrast=False,batch_size=2),
        dict(base,name='resnet320_gray',architecture='resnet18',contrast=False),
        dict(base,name='resnet320_contrast',architecture='resnet18'),
        dict(base,name='resnet320_tversky',architecture='resnet18',loss='tversky'),
        dict(base,name='efficient320_gray',architecture='efficientnet_b0',contrast=False,batch_size=2),
    ]

def study(args):
    STUDY.mkdir(parents=True,exist_ok=True);cfgs=configurations()
    dump(STUDY/'study_plan.json',dict(configurations=cfgs,selection_data='original train and val only',
        old_test_policy='27 original test patients excluded from all fits and calibration; previously inspected in v1, so later comparison is retrospective, not pristine external validation',
        followup='Fit two additional independent seeds of best validation architecture; consider validation-only probability ensemble. No test-driven architecture or thresholds.',
        sources=['https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.resnet18.html','https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html']))
    results=[]
    for cfg in cfgs:
        if args.only and cfg['name'] not in args.only:continue
        try:results.append(fit(cfg,STUDY/'runs'/cfg['name'],torch.device(args.device),args.epochs))
        except torch.OutOfMemoryError:
            gc.collect();torch.cuda.empty_cache();dump(STUDY/'oom.json',dict(run=cfg['name'],action='Stop and restore NLP job; do not kill or alter the other job'))
            raise
        dump(STUDY/'completed_runs.json',results)

def main():
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda');ap.add_argument('--epochs',type=int,default=130);ap.add_argument('--only',nargs='*')
    args=ap.parse_args();study(args)

if __name__=='__main__':main()
