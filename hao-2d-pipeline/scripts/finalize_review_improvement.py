"""Refit a frozen validation-selected recipe, compare once, and export predictions.

No choice in this file is made from the old test results. The test was previously
inspected in v1 and is explicitly described as a retrospective comparison cohort.
"""
import argparse,csv,gc,json,math,random,time
from pathlib import Path
from datetime import datetime,timezone
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
from scipy import ndimage
import torch
from torch import nn
from torch.utils.data import DataLoader
import improve_review_model as m
from train_review_unet import ROOT,ReviewUNet,ReviewDataset,predict,clean_color,readrgb,sha,dump,csvwrite

def frozen():return json.loads((m.STUDY/'selection_frozen.json').read_text(encoding='utf-8'))

def refit_member(member,device):
    name=member['run']
    if name=='v1_control':return dict(member,checkpoint=str(m.DATA/'best_model.pt'),refit=False)
    run=m.STUDY/'runs'/name;original=torch.load(run/'best.pt',map_location='cpu',weights_only=False)
    cfg=original['config'];epochs=original['epoch'];out=m.STUDY/'refit'/name;out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return json.loads((out/'complete.json').read_text())
    train=[r for r in m.get_rows() if r['split'] in ['train','val']]
    assert not {r['patient'] for r in train}&{r['patient'] for r in m.get_rows('test')}
    m.seed_all(cfg['seed']);ds=m.ImprovedDataset(train,cfg,True);model=m.build(cfg,True).to(device)
    params=m.optimizer_groups(model,cfg)
    opt=torch.optim.AdamW(params,weight_decay=.0001);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['epochs'],eta_min=.000003)
    scaler=torch.amp.GradScaler('cuda',enabled=False);loader=DataLoader(ds,batch_size=cfg['batch_size'],shuffle=True,num_workers=2,persistent_workers=True,pin_memory=True,worker_init_fn=m.worker_init)
    history=[];started=time.monotonic();accum=max(1,8//cfg['batch_size'])
    plan=dict(epochs=epochs,config=cfg,patients=len({r['patient'] for r in train}),images=len(train),patient_ids=sorted({r['patient'] for r in train}),
        refit_script_sha256=sha(__file__),common_training_source_sha256=sha(Path(m.__file__)),precision='BF16 forward; FP32 loss and parameters',
        selection='Epoch count and all hyperparameters frozen from original train/val fits. Refit train+val, no test feedback, no early stopping or new threshold selection.')
    dump(out/'refit_plan.json',plan)
    for epoch in range(1,epochs+1):
        model.train();losses=[];opt.zero_grad(set_to_none=True)
        for step,(x,y,w) in enumerate(loader):
            x,y,w=x.to(device),y.to(device),w.to(device);group=min(accum,len(loader)-(step//accum)*accum)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):logits=model(x)
            loss=m.loss_fn(logits.float(),y,w,cfg)
            if not torch.isfinite(loss):raise FloatingPointError(f'Non-finite refit loss at epoch={epoch},step={step}')
            scaler.scale(loss/group).backward();losses.append(float(loss.detach()))
            if (step+1)%accum==0 or step+1==len(loader):
                scaler.unscale_(opt);nn.utils.clip_grad_norm_(model.parameters(),3,error_if_nonfinite=True);scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
        scheduler.step();h=dict(epoch=epoch,loss=float(np.mean(losses)),elapsed_seconds=time.monotonic()-started);history.append(h)
        if epoch==1 or epoch%10==0 or epoch==epochs:print('REFIT',name,json.dumps(h),flush=True)
        csvwrite(out/'history.csv',history);dump(out/'progress.json',h)
    cfg=dict(cfg,refit=True,refit_partitions=['train','val'],refit_patients=146)
    torch.save(dict(state_dict=model.state_dict(),config=cfg,epoch=epochs,refit_plan=plan),out/'model.pt')
    result=dict(member,checkpoint=str(out/'model.pt'),checkpoint_sha256=sha(out/'model.pt'),refit=True,epochs=epochs,elapsed_seconds=time.monotonic()-started)
    dump(out/'complete.json',result);del model,opt,scaler,ds;gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    return result

def refit(device):
    sel=frozen();plan=dict(selection_sha256=sha(m.STUDY/'selection_frozen.json'),started_utc=datetime.now(timezone.utc).isoformat(),
        primary_deployment='Refit selected non-control members on all 146 original train+val patients; original 27 test patients remain excluded. Threshold, TTA and ensemble weights remain frozen.',members=sel['members'])
    dump(m.STUDY/'refit_protocol_frozen.json',plan)
    members=[refit_member(member,device) for member in sel['members']]
    model=dict(sel,members=members,training_partitions=['train','val'],selection_sha256=plan['selection_sha256'],completed_utc=datetime.now(timezone.utc).isoformat())
    dump(m.STUDY/'deployment_model.json',model);return model

def member_model(member,device):
    path=Path(member.get('checkpoint',m.DATA/'best_model.pt' if member['run']=='v1_control' else m.STUDY/'runs'/member['run']/'best.pt'))
    assert sha(path)==member['checkpoint_sha256'],path
    ck=torch.load(path,map_location='cpu',weights_only=False);cfg=ck['config']
    model=ReviewUNet(cfg['base']) if member['run']=='v1_control' else m.build(cfg)
    model.load_state_dict(ck['state_dict']);model=model.to(device).eval();return model,cfg

def predict_rows(recipe,rows,device):
    result=np.zeros((len(rows),256,256),np.float32)
    for member in recipe['members']:
        model,cfg=member_model(member,device)
        if member['run']=='v1_control':
            ds=ReviewDataset(rows,m.DATA,256);ps,_=predict(model,DataLoader(ds,batch_size=1),device)
        else:
            ds=m.ImprovedDataset(rows,cfg);ps=m.to_eval(m.probs(model,ds,device,member['tta']),ds)
        result+=ps*member['weight'];del model,ds;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
    return result

def binary(p,threshold,area):
    a=p>=threshold
    if area:
        labels,n=ndimage.label(a);counts=np.bincount(labels.ravel());counts[0]=0;a=np.isin(labels,np.flatnonzero(counts>=area))
    return a

def native_from_grid(p,h,w,nearest=False):
    side=max(h,w);sq=cv2.resize(p.astype(np.float32),(side,side),interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)
    top=(side-h)//2;left=(side-w)//2;return sq[top:top+h,left:left+w]

def evaluate(device):
    selection=frozen();deployment=json.loads((m.STUDY/'deployment_model.json').read_text(encoding='utf-8'))
    # First actual test-reference read occurs after both protocols and weights are frozen.
    rows=m.get_rows('test');ys=m.targets_eval(rows);old=json.loads((m.DATA/'metrics.json').read_text(encoding='utf-8'))
    original=predict_rows(selection,rows,device);ps=predict_rows(deployment,rows,device)
    v1=dict(members=[dict(run='v1_control',tta='none',weight=1.,checkpoint_sha256=sha(m.DATA/'best_model.pt'))])
    baseline=predict_rows(v1,rows,device);bs=m.scores(baseline,ys,old['threshold']);final=m.scores(ps,ys,deployment['threshold'],deployment['min_area'])
    selected=m.scores(original,ys,selection['threshold'],selection['min_area'])
    assert abs(bs['positive_dice']-old['test']['positive_macro_dice'])<.002
    pos=ys.sum((1,2))>0;diff=np.array(final['per_image_dice'])[pos]-np.array(bs['per_image_dice'])[pos]
    rng=np.random.default_rng(20261116);samples=rng.choice(diff,(5000,len(diff)),replace=True).mean(1)
    paired=dict(n_positive_patients=int(pos.sum()),mean_change=float(diff.mean()),bootstrap_95_interval=np.quantile(samples,[.025,.975]).tolist(),
        improved_patients=int((diff>.001).sum()),worse_patients=int((diff<-.001).sum()),unchanged_patients=int((np.abs(diff)<=.001).sum()))
    bytype={}
    for kind in sorted({r['reference_type'] for r in rows}):
        ids=[i for i,r in enumerate(rows) if r['reference_type']==kind]
        bytype[kind]=dict(n=len(ids),v1_dice=float(np.array(bs['per_image_dice'])[ids].mean()),v2_dice=float(np.array(final['per_image_dice'])[ids].mean()))
    bysize={}
    for label,condition in [('small_under_1pct',lambda r:0<r['reference_area_pct']<1),('at_least_1pct',lambda r:r['reference_area_pct']>=1)]:
        ids=[i for i,r in enumerate(rows) if condition(r)]
        bysize[label]=dict(n=len(ids),v1_dice=float(np.array(bs['per_image_dice'])[ids].mean()),v2_dice=float(np.array(final['per_image_dice'])[ids].mean()))
    result=dict(v1_test=bs,selected_119_patient_ensemble_test=selected,refit_146_patient_deployment_test=final,paired_change=paired,by_reference=bytype,by_lesion_size=bysize,
        evaluated_utc=datetime.now(timezone.utc).isoformat(),selection_sha256=sha(m.STUDY/'selection_frozen.json'),deployment_sha256=sha(m.STUDY/'deployment_model.json'),
        caveat='Retrospective internal comparison to previously inspected v1 test cohort. Agreement with coarse/reconstructed references, not diagnosis accuracy. No post-test model selection.',
        grid='same original 256x256 padded grid as v1')
    np.save(m.STUDY/'test_probabilities.npy',ps.astype(np.float32));np.save(m.STUDY/'test_v1_probabilities.npy',baseline.astype(np.float32));np.save(m.STUDY/'test_pre_refit_probabilities.npy',original.astype(np.float32))
    dump(m.STUDY/'comparison.json',result)
    directory=m.STUDY/'test_predictions';directory.mkdir(exist_ok=True);records=[]
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    for i,(p,r) in enumerate(zip(ps,rows)):
        mask=binary(p,deployment['threshold'],deployment['min_area']);rgb=readrgb(m.DATA/r['image']);h,w=rgb.shape[:2]
        native=native_from_grid(mask,h,w,True)>0;prob=native_from_grid(p,h,w);ref=np.asarray(Image.open(m.DATA/r['reference']))>0
        oldmask=native_from_grid(baseline[i]>=old['threshold'],h,w,True)>0
        Image.fromarray(native.astype(np.uint8)*255).save(directory/f"{r['key']}_mask.png");np.save(directory/f"{r['key']}_probability.npy",prob.astype(np.float16))
        arrays=[]
        for a,color in [(None,None),(ref,[255,195,0]),(oldmask,[255,100,65]),(native,[45,210,165])]:
            over=rgb.copy()
            if a is not None:over[a]=(.55*over[a]+.45*np.array(color)).astype(np.uint8)
            arrays.append(over)
        panel=Image.new('RGB',(1440,390),'#111923');dr=ImageDraw.Draw(panel)
        dr.text((12,8),f"{r['slice']} | v1 Dice {bs['per_image_dice'][i]:.3f} -> v2 Dice {final['per_image_dice'][i]:.3f}",fill='white',font=font)
        for j,(a,label) in enumerate(zip(arrays,['Input','Approximate reference','v1 prediction','v2 prediction'])):
            tile=ImageOps.contain(Image.fromarray(a),(350,310));panel.paste(tile,(j*360+(360-tile.width)//2,65+(310-tile.height)//2));dr.text((j*360+12,39),label,fill='white',font=font)
        panel.save(directory/f"{r['key']}_comparison.jpg",quality=92)
        records.append(dict(patient=r['patient'],slice=r['slice'],reference_type=r['reference_type'],reference_area_pct=r['reference_area_pct'],v1_dice=bs['per_image_dice'][i],v2_dice=final['per_image_dice'][i],dice_change=final['per_image_dice'][i]-bs['per_image_dice'][i],v1_predicted_pixels=bs['predicted_pixels'][i],v2_predicted_pixels=final['predicted_pixels'][i],comparison=f"test_predictions/{r['key']}_comparison.jpg"))
    csvwrite(m.STUDY/'test_comparison.csv',records)
    print('FINAL COMPARISON',json.dumps(result),flush=True)

def predict_all(device):
    recipe=json.loads((m.STUDY/'deployment_model.json').read_text(encoding='utf-8'))
    paths=sorted((ROOT/'output/image_audit/png').glob('*.png'));out=m.STUDY/'all_predictions';out.mkdir(exist_ok=True)
    # Float32 accumulated probabilities; model members are loaded one at a time.
    mmap=np.lib.format.open_memmap(out/'ensemble_grid_probabilities.npy',mode='w+',dtype=np.float32,shape=(len(paths),256,256));mmap[:]=0
    geometry_list=[]
    for index,member in enumerate(recipe['members']):
        model,cfg=member_model(member,device)
        with torch.inference_mode():
            for i,path in enumerate(paths):
                rgb=readrgb(path);rgb,erased=clean_color(rgb);h,w=rgb.shape[:2]
                if index==0:geometry_list.append((h,w,erased))
                if member['run']=='v1_control':
                    gray=np.asarray(Image.fromarray(rgb).convert('L'));side=max(h,w);sq=np.zeros((side,side),np.uint8);yy=(side-h)//2;xx=(side-w)//2;sq[yy:yy+h,xx:xx+w]=gray
                    x=cv2.resize(sq,(256,256),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
                    with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):p=model(torch.from_numpy(x)[None,None].to(device)).sigmoid().float()[0,0].cpu().numpy()
                else:
                    x,g=m.geometry(rgb,cfg['size'],cfg['body_crop'],cfg.get('strict_color',False))
                    if not cfg['contrast']:x=x[[0,0,0]]
                    x=torch.from_numpy(x)[None].to(device);p=0.;n=0
                    for scale in ([1.,.8] if member['tta']=='multiscale' else [1.]):
                        v=nn.functional.interpolate(x,scale_factor=scale,mode='bilinear',align_corners=False) if scale!=1 else x
                        for flip in ([False,True] if member['tta']!='none' else [False]):
                            vv=torch.flip(v,[-1]) if flip else v
                            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):z=model(vv).sigmoid().float()
                            if flip:z=torch.flip(z,[-1])
                            if z.shape[-2:]!=x.shape[-2:]:z=nn.functional.interpolate(z,size=x.shape[-2:],mode='bilinear',align_corners=False)
                            p=p+z;n+=1
                    p=m.evaluation_grid(m.to_native((p/n)[0,0].cpu().numpy(),g))
                mmap[i]+=p*member['weight']
                if (i+1)%150==0:print('PREDICT',member['run'],i+1,'/',len(paths),flush=True)
        del model;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
        mmap.flush()
    records=[];by={str(r['patient']):r['split'] for r in m.get_rows()}
    for i,path in enumerate(paths):
        p=np.array(mmap[i]);h,w,erased=geometry_list[i];mask=binary(p,recipe['threshold'],recipe['min_area'])
        native=native_from_grid(mask,h,w,True)>0;prob=native_from_grid(p,h,w);target=out/path.stem;target.mkdir(exist_ok=True)
        Image.fromarray(native.astype(np.uint8)*255).save(target/'tumor_region_mask.png');np.save(target/'tumor_region_probability.npy',prob.astype(np.float16))
        rgb=readrgb(path);rgb[native]=(.55*rgb[native]+.45*np.array([45,210,165])).astype(np.uint8);Image.fromarray(rgb).save(target/'overlay.jpg',quality=90)
        patient=str(int(path.stem.split('-')[0]));partition=by.get(patient,'unreviewed')
        records.append(dict(source=path.name,width=w,height=h,predicted_region_pixels=int(native.sum()),predicted_region_area_pct=float(native.mean()*100),
            reference_partition=partition,used_for_deployment_training=partition in ['train','val'],prediction_verified=False,removed_annotation_pixels=erased,result_folder=path.stem))
    csvwrite(out/'predictions.csv',records);dump(out/'run.json',dict(images=len(records),recipe_sha256=sha(m.STUDY/'deployment_model.json'),
        grid='ensemble probabilities and component filtering on original 256x256 padded grid; binary mask resized with nearest interpolation',meaning='Unverified coarse tumor-region prediction. No new accuracy estimate.'))
    print('ALL PREDICTIONS COMPLETE',len(records),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda');ap.add_argument('--stage',choices=['all','refit','evaluate','predict'],default='all');args=ap.parse_args()
    torch.set_num_threads(4);device=torch.device(args.device)
    if args.stage in ['all','refit']:refit(device)
    if args.stage in ['all','evaluate']:evaluate(device)
    if args.stage in ['all','predict']:predict_all(device)

if __name__=='__main__':main()
