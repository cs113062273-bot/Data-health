"""Prompt-free, inference-only PNG/JPG liver and candidate lesion segmentation.

Runs two separately pretrained 2D models locally. Candidate lesion predictions
are unvalidated and have shown substantial errors on this screenshot cohort.
"""
from __future__ import annotations
import os
os.environ['KERAS_BACKEND']='torch'
import argparse
import csv
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
from scipy import ndimage
import torch
from monai.networks.nets import UNet
from hybrid_keras import load_hybrid

ROOT=Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def load_models(device):
    path=ROOT/'models/monai_2d/model.pth'
    provenance=json.loads((path.parent/'provenance.json').read_text())
    if sha256(path)!=provenance['sha256']:
        raise ValueError('Liver checkpoint hash mismatch')
    liver=UNet(spatial_dims=2,in_channels=1,out_channels=1,
               channels=(32,64,128,256,512),strides=(2,2,2,2),num_res_units=2)
    liver.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    liver.to(device).eval()
    lesion=load_hybrid(ROOT/'models/hybrid_2d/best_hybrid_checkpoint.h5',device)
    return liver,lesion


def predict(image,liver,lesion,device):
    gray=image.convert('L')
    # These are display images; their existing window is retained. There is no
    # reverse conversion to HU. Resize and scale match the models' raster path.
    x=np.asarray(gray.resize((256,256),Image.Resampling.BICUBIC)).astype(np.float32)/255.
    y=np.asarray(gray.resize((128,128),Image.Resampling.BICUBIC)).astype(np.float32)/255.
    with torch.inference_mode():
        liver_score=liver(torch.from_numpy(x)[None,None].to(device)).sigmoid()[0,0].cpu().numpy()
        lesion_score=lesion([torch.from_numpy(y)[None,:,:,None].to(device)],training=False)[0,:,:,0].cpu().numpy()
    if not np.isfinite(liver_score).all() or not np.isfinite(lesion_score).all():
        raise ValueError('Nonfinite model output')
    # Threshold on each native model grid, then restore categorical masks with
    # nearest-neighbor interpolation. Restore score maps separately with linear.
    liver_mask=cv2.resize((liver_score>.5).astype(np.uint8),image.size,interpolation=cv2.INTER_NEAREST)>0
    lesion_mask=cv2.resize((lesion_score>.5).astype(np.uint8),image.size,interpolation=cv2.INTER_NEAREST)>0
    liver_score=cv2.resize(liver_score,image.size,interpolation=cv2.INTER_LINEAR)
    lesion_score=cv2.resize(lesion_score,image.size,interpolation=cv2.INTER_LINEAR)
    return liver_mask,lesion_mask,liver_score,lesion_score


def figures(image,liver,lesion,label):
    rgb=np.asarray(image.convert('RGB'))
    colored=np.zeros_like(rgb)
    colored[liver]=[35,195,125]
    colored[lesion]=[255,80,65]
    overlay=rgb.copy()
    for mask,color in [(liver,np.array([35,195,125])),(lesion,np.array([255,80,65]))]:
        overlay[mask]=np.rint(rgb[mask]*.6+color*.4).astype(np.uint8)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',20)
    small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    result=Image.new('RGB',(1440,600),'#111923')
    draw=ImageDraw.Draw(result)
    draw.text((18,12),f'{label} | Automatic 2D pretrained models',fill='white',font=font)
    for i,(array,title) in enumerate([(rgb,'Original'),(colored,'Model candidate masks'),(overlay,'Overlay')]):
        tile=ImageOps.contain(Image.fromarray(array),(460,450))
        result.paste(tile,(i*480+(480-tile.width)//2,85+(450-tile.height)//2))
        draw.text((i*480+18,52),title,fill='white',font=font)
    draw.text((18,548),'Green: predicted liver | Red: candidate lesion | Research output; review required',fill='#efc96f',font=small)
    draw.text((18,574),'Lesion model shows errors on these screenshots. A positive mask is not a diagnosis.',fill='#efc96f',font=small)
    return Image.fromarray(overlay),Image.fromarray(colored),result


def write_csv(path,rows,fields=None):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'output/image_audit/png')
    parser.add_argument('--output',type=Path,default=ROOT/'output/automatic_2d')
    parser.add_argument('--samples',nargs='*')
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args=parser.parse_args()
    if args.input.resolve()==args.output.resolve() or args.input.resolve() in args.output.resolve().parents:
        parser.error('Output must be outside input directory')
    paths=sorted(p for p in args.input.rglob('*') if p.suffix.lower() in {'.png','.jpg','.jpeg'})
    if args.samples:
        paths=[p for p in paths if p.stem in set(args.samples) or p.stem.rsplit('_',2)[0] in set(args.samples)]
    if not paths:
        parser.error('No matching PNG/JPG inputs')
    if len({p.stem for p in paths})!=len(paths):
        parser.error('Input filename stems must be unique to prevent output collisions')
    if args.device=='cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable; use --device cpu')
    torch.set_num_threads(4)
    liver_model,lesion_model=load_models(args.device)
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    entries,errors=[],[]
    start=time.monotonic()
    # Preserve the original source mapping supplied by the screenshot audit.
    audit=ROOT/'output/image_audit/images.csv'
    source_map={}
    if audit.exists() and args.input.resolve()==(ROOT/'output/image_audit/png').resolve():
        with audit.open(encoding='utf-8-sig',newline='') as stream:
            source_map={Path(r['png']).name:r['source'] for r in csv.DictReader(stream)}
    for i,path in enumerate(paths,1):
        try:
            with Image.open(path) as raw:
                image=raw.convert('RGB')
            liver,lesion,ls,ts=predict(image,liver_model,lesion_model,args.device)
            case=out/path.stem
            case.mkdir(exist_ok=True)
            image.save(case/'original.png')
            Image.fromarray(liver.astype(np.uint8)*255).save(case/'liver_mask.png')
            Image.fromarray(lesion.astype(np.uint8)*255).save(case/'lesion_mask.png')
            # Preserve both independent masks, including lesions outside the
            # predicted liver; never hide inconsistent candidates by clipping.
            labels=liver.astype(np.uint8)
            labels[lesion]=2
            Image.fromarray(labels).save(case/'labels.png')
            original=source_map.get(path.name,path.name)
            overlay,color,figure=figures(image,liver,lesion,original)
            overlay.save(case/'overlay.png')
            color.save(case/'mask_color.png')
            figure.save(case/'comparison.jpg',quality=93)
            np.savez_compressed(case/'scores.npz',liver=ls.astype(np.float16),lesion=ts.astype(np.float16))
            _,n=ndimage.label(lesion,structure=np.ones((3,3),int))
            count=int(lesion.sum())
            outside=int((lesion&~liver).sum())
            row=dict(source=original,png=path.name,filename_group=Path(original).stem.split('-')[0],
                     width=image.width,height=image.height,liver_pixels=int(liver.sum()),
                     candidate_lesion_pixels=count,candidate_lesion_present=count>0,
                     candidate_lesion_components=n,lesion_outside_predicted_liver_pixels=outside,
                     lesion_outside_fraction=outside/count if count else 0.,
                     qc_status='unvalidated_lesion_model',clinical_review='pending',
                     ground_truth_available=False,result_folder=path.stem)
            entries.append(row)
            if i<=10 or i%50==0:
                print(f'{i}/{len(paths)} {original}: liver={liver.sum()}, candidate lesion={count}',flush=True)
        except Exception as exc:
            errors.append(dict(source=str(path),error=str(exc)))
            print(f'ERROR {path.name}: {exc}',flush=True)
    group_rows=[]
    for group in sorted({r['filename_group'] for r in entries},key=lambda x:(0,int(x)) if x.isdigit() else (1,x)):
        items=[r for r in entries if r['filename_group']==group]
        group_rows.append(dict(filename_group=group,image_count=len(items),
            candidate_positive_images=sum(r['candidate_lesion_present'] for r in items),
            any_candidate_lesion=any(r['candidate_lesion_present'] for r in items),
            status='model_candidates_only_not_a_diagnosis',clinical_review='pending'))
    manifest=dict(created_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),
        input=str(args.input.resolve()),device=args.device,torch_version=torch.__version__,
        models={name:json.loads((ROOT/f'models/{name}/provenance.json').read_text()) for name in ['monai_2d','hybrid_2d']},
        preprocessing='RGB -> grayscale, preserve display window; liver resize 256x256 /255; lesion resize 128x128 /255; threshold 0.5 on model grid; nearest-neighbor mask restoration',
        model_domain_limit='Liver model originally windowed HU [-30,140]; here screenshots are already windowed and only scaled /255. Lesion source has no verifiable training cohort or held-out validation documentation.',
        quality='Sample liver masks improved over MSD baseline. Candidate lesion masks have visually apparent errors; no clinical accuracy claim.',
        labels={'0':'background','1':'predicted_liver','2':'candidate_lesion'},
        masks_independent=True,spatial_prompts=False,retrained=False,all_inference_local=True,
        processed_count=len(entries),requested_count=len(paths),filename_group_count=len(group_rows),
        candidate_positive_image_count=sum(r['candidate_lesion_present'] for r in entries),
        candidate_positive_filename_group_count=sum(g['any_candidate_lesion'] for g in group_rows),
        elapsed_seconds=time.monotonic()-start,errors=errors)
    write_csv(out/'predictions.csv',entries,['source','png','filename_group','width','height','liver_pixels','candidate_lesion_pixels','candidate_lesion_present','candidate_lesion_components','lesion_outside_predicted_liver_pixels','lesion_outside_fraction','qc_status','clinical_review','ground_truth_available','result_folder'])
    write_csv(out/'filename_groups.csv',group_rows,['filename_group','image_count','candidate_positive_images','any_candidate_lesion','status','clinical_review'])
    (out/'run.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(manifest,ensure_ascii=True,indent=2),flush=True)
    if errors:
        raise SystemExit(1)


if __name__=='__main__':
    main()
