"""Automatic 2D screenshot segmentation with the public Maor Oz 3-class U-Net.

No training, boxes, points, pseudo-volumes, or physical-unit measurements.
The image-domain adaptation is exploratory; predictions are not validated labels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
import os
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy import ndimage
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


def load_model(checkpoint:Path,device):
    # Execute the original checkpoint's saved Keras graph. No architecture port
    # or approximate state-dict matching is used in the delivered pipeline.
    os.environ['KERAS_BACKEND']='torch'
    import keras
    class LegacyTranspose(keras.layers.Conv2DTranspose):
        @classmethod
        def from_config(cls,config):
            config=dict(config)
            if config.pop('groups',1)!=1:
                raise ValueError('Unsupported grouped transpose convolution')
            return cls(**config)
    saved=keras.models.load_model(checkpoint,compile=False,custom_objects={'Conv2DTranspose':LegacyTranspose})
    if saved.input_shape!=(None,256,256,1) or saved.output_shape!=(None,256,256,3):
        raise ValueError('Unexpected saved model dimensions')
    saved.to(device)
    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.saved=saved
        def forward(self,x):
            return self.saved([x.permute(0,2,3,1)],training=False).permute(0,3,1,2)
    return Wrapper().eval()


def prepare(path,size=256):
    with Image.open(path) as image:
        rgb=np.asarray(image.convert("RGB"))
        gray=np.asarray(image.convert("L"))
    height,width=gray.shape
    side=max(height,width)
    top,left=(side-height)//2,(side-width)//2
    square=np.zeros((side,side),np.uint8)
    square[top:top+height,left:left+width]=gray
    resized=cv2.resize(square,(size,size),interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return rgb,resized,dict(height=height,width=width,side=side,top=top,left=left)


def native_scores(scores,geometry):
    full=np.stack([cv2.resize(c,(geometry['side'],geometry['side']),interpolation=cv2.INTER_LINEAR) for c in scores])
    y,x=geometry['top'],geometry['left']
    return full[:,y:y+geometry['height'],x:x+geometry['width']]


def dump_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]) if rows else ['source'])
        writer.writeheader()
        writer.writerows(rows)


def comparison(rgb,labels,name):
    colors=np.array([[0,0,0],[35,195,125],[255,80,65]],dtype=np.uint8)
    overlay=rgb.copy()
    for class_id in [1,2]:
        mask=labels==class_id
        overlay[mask]=np.rint(rgb[mask]*0.60+colors[class_id]*0.40).astype(np.uint8)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',20)
    small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    result=Image.new('RGB',(1440,590),'#111923')
    draw=ImageDraw.Draw(result)
    draw.text((18,12),f'{name} | pretrained 2D U-Net | exploratory prediction',fill='white',font=font)
    for i,(array,title) in enumerate([(rgb,'Original screenshot'),(colors[labels],'Predicted masks'),(overlay,'Overlay')]):
        tile=ImageOps.contain(Image.fromarray(array),(460,450))
        result.paste(tile,(i*480+(480-tile.width)//2,85+(450-tile.height)//2))
        draw.text((i*480+18,52),title,fill='white',font=font)
    draw.text((18,548),'Green: liver parenchyma | Red: predicted lesion | No ground truth supplied',fill='#efc96f',font=small)
    return Image.fromarray(overlay),Image.fromarray(colors[labels]),result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'output/image_audit/png')
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'models/maor_2d/weights_Liver.h5')
    parser.add_argument('--output',type=Path,default=ROOT/'output/segmentation_2d')
    parser.add_argument('--samples',nargs='*',help='Optional original filename stems, e.g. 01-1 201-1')
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--stats',type=Path,default=ROOT/'output/normalization_2d.json')
    args=parser.parse_args()
    files=sorted(p for p in args.input.rglob('*') if p.suffix.lower() in {'.png','.jpg','.jpeg'})
    if not files:
        parser.error('No 2D PNG/JPG files found')
    if not args.checkpoint.is_file():
        parser.error('Pretrained checkpoint missing')
    if args.input.resolve()==args.output.resolve() or args.input.resolve() in args.output.resolve().parents:
        parser.error('Keep output outside input directory')
    # Match the original author's aggregate test-set z-score normalization,
    # explicitly adapting display screenshots to its 8-bit input domain.
    if args.stats.exists():
        stats=json.loads(args.stats.read_text(encoding='utf-8'))
        if stats['input_directory']!=str(args.input.resolve()) or stats['file_count']!=len(files):
            raise ValueError('Normalization stats belong to a different input set')
    else:
        total,total_sq,count=0.,0.,0
        for i,path in enumerate(files):
            _,pixels,_=prepare(path)
            total+=pixels.sum(dtype=np.float64)
            total_sq+=np.square(pixels,dtype=np.float64).sum()
            count+=pixels.size
        mean=total/count
        std=float(np.sqrt(total_sq/count-mean**2))
        if std<1e-6:
            raise ValueError('Constant images cannot be normalized')
        stats=dict(input_directory=str(args.input.resolve()),file_count=len(files),mean=mean,std=std,
                   geometry='center square zero padding, resize 256x256; inverse mapping to native size',
                   normalization='aggregate input cohort grayscale z-score; screenshot-domain adaptation')
        args.stats.parent.mkdir(parents=True,exist_ok=True)
        args.stats.write_text(json.dumps(stats,indent=2),encoding='utf-8')
    if args.samples:
        wanted=set(args.samples)
        files=[p for p in files if p.stem in wanted or p.stem.rsplit('_',2)[0] in wanted]
        if not files:
            parser.error('No sample filenames matched')
    device=torch.device(args.device)
    if args.device=='cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable; use --device cpu')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    model=load_model(args.checkpoint,device)
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    with args.checkpoint.open('rb') as stream:
        sha=hashlib.file_digest(stream,'sha256').hexdigest()
    manifest=dict(created_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),model='Maor Oz MSD Liver 2D U-Net',
                  checkpoint_sha256=sha,device=str(device),torch_version=torch.__version__,normalization=stats,
                  class_map={'0':'background','1':'liver_parenchyma','2':'tumor_or_lesion'},
                  liver_mask_definition='union of labels 1 and 2',retrained=False,spatial_prompts=False,
                  validity='Exploratory screenshot-domain adaptation. No ground-truth accuracy estimate.',
                  entries=[],errors=[])
    rows=[]
    started=time.monotonic()
    for i,path in enumerate(files,1):
        rgb,pixels,geometry=prepare(path)
        normalized=((pixels-stats['mean'])/stats['std']).astype(np.float32)
        tensor=torch.from_numpy(normalized)[None,None].to(device)
        try:
            with torch.inference_mode():
                scores=model(tensor)[0].cpu().numpy()
            if scores.shape!=(3,256,256) or not np.isfinite(scores).all():
                raise ValueError('Invalid model output')
            scores=native_scores(scores,geometry)
            labels=scores.argmax(axis=0).astype(np.uint8)
            liver,lesion=labels>0,labels==2
            case_dir=out/path.stem
            case_dir.mkdir(exist_ok=True)
            Image.fromarray(rgb).save(case_dir/'original.png')
            Image.fromarray(labels).save(case_dir/'labels.png')
            Image.fromarray(liver.astype(np.uint8)*255).save(case_dir/'liver_mask.png')
            Image.fromarray(lesion.astype(np.uint8)*255).save(case_dir/'lesion_mask.png')
            overlay,colored,figure=comparison(rgb,labels,path.stem.split('_')[0])
            overlay.save(case_dir/'overlay.png')
            colored.save(case_dir/'mask_color.png')
            figure.save(case_dir/'comparison.jpg',quality=93)
            np.savez_compressed(case_dir/'scores.npz',scores=scores.astype(np.float16))
            _,components=ndimage.label(lesion,structure=np.ones((3,3),int))
            row=dict(source=path.name,filename_group=path.stem.split('-')[0],
                     width=geometry['width'],height=geometry['height'],liver_pixels=int(liver.sum()),
                     predicted_lesion_pixels=int(lesion.sum()),predicted_lesion_present=bool(lesion.any()),
                     predicted_lesion_components=int(components),clinical_review='pending',
                     ground_truth_available=False,result_folder=path.stem)
            rows.append(row)
            manifest['entries'].append(row)
            print(f'{i}/{len(files)} {path.name}: liver={liver.sum()} lesion={lesion.sum()} pixels',flush=True)
        except Exception as exc:
            manifest['errors'].append(dict(source=str(path),error=str(exc)))
            print(f'ERROR {path.name}: {exc}',flush=True)
    manifest['elapsed_seconds']=time.monotonic()-started
    manifest['processed_count']=len(rows)
    manifest['predicted_lesion_positive_image_count']=sum(r['predicted_lesion_present'] for r in rows)
    manifest['predicted_lesion_positive_filename_group_count']=len({r['filename_group'] for r in rows if r['predicted_lesion_present']})
    (out/'run.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    dump_csv(out/'predictions.csv',rows)
    print(json.dumps({k:manifest[k] for k in ['processed_count','predicted_lesion_positive_image_count','elapsed_seconds','errors']}),flush=True)
    if manifest['errors']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
