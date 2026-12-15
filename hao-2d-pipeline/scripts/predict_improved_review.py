"""Portable inference for the frozen v2 ensemble. No labels or review files needed."""
import argparse,gc,json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
import improve_review_model as m
from train_review_unet import ROOT,ReviewUNet,clean_color,sha,csvwrite,dump
from predict_review_unet import load_input

@torch.inference_mode()
def member_probability(model,cfg,member,rgb,device):
    if member['run']=='v1_control':
        gray=np.asarray(Image.fromarray(rgb).convert('L'));h,w=gray.shape;side=max(h,w);square=np.zeros((side,side),np.uint8)
        yy=(side-h)//2;xx=(side-w)//2;square[yy:yy+h,xx:xx+w]=gray
        x=cv2.resize(square,(256,256),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
        with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):p=model(torch.from_numpy(x)[None,None].to(device)).sigmoid().float()
        return p[0,0].cpu().numpy()
    x,g=m.geometry(rgb,cfg['size'],cfg['body_crop'],cfg.get('strict_color',False))
    if not cfg['contrast']:x=x[[0,0,0]]
    x=torch.from_numpy(x)[None].to(device);total=0.;count=0
    for scale in ([1.,.8] if member['tta']=='multiscale' else [1.]):
        v=nn.functional.interpolate(x,scale_factor=scale,mode='bilinear',align_corners=False) if scale!=1 else x
        for flip in ([False,True] if member['tta']!='none' else [False]):
            vv=torch.flip(v,[-1]) if flip else v
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):p=model(vv).sigmoid().float()
            if flip:p=torch.flip(p,[-1])
            if p.shape[-2:]!=x.shape[-2:]:p=nn.functional.interpolate(p,size=x.shape[-2:],mode='bilinear',align_corners=False)
            total=total+p;count+=1
    return m.evaluation_grid(m.to_native((total/count)[0,0].cpu().numpy(),g))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--recipe',type=Path,default=ROOT/'output/physician_review_improvement_v2/deployment_model.json')
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');args=ap.parse_args();torch.set_num_threads(4)
    src=args.input.resolve();out=args.output.resolve();recipe_path=args.recipe.resolve();recipe=json.loads(recipe_path.read_text(encoding='utf-8'));device=torch.device(args.device)
    if out==src or src in out.parents:raise ValueError('Keep output outside input directory')
    paths=sorted(p for p in src.rglob('*') if p.suffix.lower() in ['.png','.jpg','.jpeg','.pdf']) if src.is_dir() else [src]
    if not paths:raise ValueError('No input images')
    out.mkdir(parents=True,exist_ok=True);ps=np.zeros((len(paths),256,256),np.float32)
    for member in recipe['members']:
        path=Path(member['checkpoint']);path=path if path.is_absolute() else recipe_path.parent/path
        assert sha(path)==member['checkpoint_sha256'],f'Checkpoint hash mismatch: {path}'
        ck=torch.load(path,map_location='cpu',weights_only=False);cfg=ck['config']
        model=ReviewUNet(cfg['base']) if member['run']=='v1_control' else m.build(cfg)
        model.load_state_dict(ck['state_dict']);model=model.to(device).eval()
        for i,path in enumerate(paths):
            rgb=load_input(path);rgb,_=clean_color(rgb);ps[i]+=member_probability(model,cfg,member,rgb,device)*member['weight']
        del model;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
    from finalize_review_improvement import binary,native_from_grid
    records=[]
    for p,path in zip(ps,paths):
        rgb=load_input(path);h,w=rgb.shape[:2];grid_mask=binary(p,recipe['threshold'],recipe['min_area']);mask=native_from_grid(grid_mask,h,w,True)>0
        target=out/path.stem;target.mkdir(exist_ok=True)
        Image.fromarray(mask.astype(np.uint8)*255).save(target/'tumor_region_mask.png');np.save(target/'tumor_region_probability.npy',native_from_grid(p,h,w).astype(np.float16))
        rgb[mask]=(.55*rgb[mask]+.45*np.array([45,210,165])).astype(np.uint8);Image.fromarray(rgb).save(target/'overlay.jpg',quality=92)
        records.append(dict(source=str(path),width=w,height=h,predicted_region_pixels=int(mask.sum()),result_folder=path.stem,review_status='unverified_prediction'))
    csvwrite(out/'predictions.csv',records);dump(out/'run.json',dict(images=len(paths),recipe_sha256=sha(recipe_path),device=str(device)))
    print('COMPLETE',len(paths),'images')

if __name__=='__main__':main()
