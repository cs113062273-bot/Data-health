"""Apply the trained review U-Net to cropped CT PNG/JPG images, or native images in PDFs."""
import argparse, io, json, time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from train_review_unet import ROOT, ReviewUNet, clean_color, sha, dump, csvwrite

def load_input(path):
    if path.suffix.lower()=='.pdf':
        import pymupdf
        with pymupdf.open(path) as doc:
            if len(doc)!=1 or len(doc[0].get_images())!=1:
                raise ValueError(f'Expected one native cropped image per PDF: {path}')
            data=doc.extract_image(doc[0].get_images()[0][0])['image']
        return np.array(Image.open(io.BytesIO(data)).convert('RGB'))
    return np.array(Image.open(path).convert('RGB'))

def preprocess(rgb,size):
    cleaned,erased=clean_color(rgb);gray=np.asarray(Image.fromarray(cleaned).convert('L'))
    h,w=gray.shape;side=max(h,w);top=(side-h)//2;left=(side-w)//2
    square=np.zeros((side,side),np.uint8);square[top:top+h,left:left+w]=gray
    x=cv2.resize(square,(size,size),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
    return x,dict(height=h,width=w,side=side,top=top,left=left),erased

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path,default=ROOT/'output/physician_review_unet_v1/best_model.pt')
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');ap.add_argument('--limit',type=int)
    args=ap.parse_args();torch.set_num_threads(4)
    inp=args.input.resolve();out=args.output.resolve()
    if out==inp or inp in out.parents:raise ValueError('Output must be outside the input directory')
    paths=sorted(p for p in inp.rglob('*') if p.suffix.lower() in ['.png','.jpg','.jpeg','.pdf']) if inp.is_dir() else [inp]
    if args.limit:paths=paths[:args.limit]
    if not paths:raise ValueError('No input images')
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False);cfg=ck['config'];dev=torch.device(args.device)
    model=ReviewUNet(cfg['base']).to(dev);model.load_state_dict(ck['state_dict']);model.eval();threshold=ck['threshold']
    out.mkdir(parents=True,exist_ok=True);started=time.monotonic();rows=[]
    splitpath=args.checkpoint.parent/'dataset_manifest.json';manifest=json.loads(splitpath.read_text(encoding='utf-8')) if splitpath.exists() else []
    bypatient={str(int(r['patient'])):r['split'] for r in manifest}
    with torch.inference_mode():
        for i,path in enumerate(paths,1):
            rgb=load_input(path);x,g,erased=preprocess(rgb,cfg['size'])
            with torch.autocast(device_type=dev.type,enabled=dev.type=='cuda'):
                p=model(torch.from_numpy(x)[None,None].to(dev)).sigmoid()[0,0].float().cpu().numpy()
            native=cv2.resize(p,(g['side'],g['side']),interpolation=cv2.INTER_LINEAR)[g['top']:g['top']+g['height'],g['left']:g['left']+g['width']]
            mask=native>=threshold;target=out/path.stem;target.mkdir(exist_ok=True)
            Image.fromarray(mask.astype(np.uint8)*255).save(target/'tumor_region_mask.png')
            np.save(target/'tumor_region_probability.npy',native.astype(np.float16))
            overlay=rgb.copy();overlay[mask]=(.55*overlay[mask]+.45*np.array([255,70,70])).astype(np.uint8)
            Image.fromarray(overlay).save(target/'overlay.jpg',quality=90)
            pid=path.stem.split('-')[0].split('_')[0]
            row=dict(source=str(path.relative_to(inp)) if inp.is_dir() else path.name,source_sha256=sha(path),
                width=g['width'],height=g['height'],predicted_region_pixels=int(mask.sum()),predicted_region_area_pct=float(mask.mean()*100),
                threshold=threshold,removed_annotation_pixels=erased,
                patient_training_partition=bypatient.get(str(int(pid)),'unreviewed') if pid.isdigit() else 'unknown',
                reviewed_reference_for_this_slice=any(r['slice']==path.stem.split('_')[0] for r in manifest),
                result_folder=path.stem,review_status='unverified_prediction')
            rows.append(row)
            if i%100==0:print(f'{i}/{len(paths)}',flush=True)
    csvwrite(out/'predictions.csv',rows)
    dump(out/'run.json',dict(model_sha256=sha(args.checkpoint),model_epoch=ck['epoch'],threshold=threshold,
        input=str(inp),images=len(rows),elapsed_seconds=time.monotonic()-started,device=str(dev),
        meaning='Predicted coarse tumor region. Not a clinical diagnosis or tumor probability. No new accuracy estimate from unlabelled images.',
        training_exposure='See per-image patient_training_partition. Predictions from training patients are not held-out evaluation.'))
    print(f'COMPLETE {len(rows)} images; {time.monotonic()-started:.1f}s',flush=True)

if __name__=='__main__':main()
