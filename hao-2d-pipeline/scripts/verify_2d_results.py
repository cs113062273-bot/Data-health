"""Verify saved-model weights and output geometry, encodings, and source integrity."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
from PIL import Image
from hybrid_keras import load_hybrid

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'output/automatic_2d')
    parser.add_argument('--report',type=Path,default=ROOT/'output/verification_2d.json')
    args=parser.parse_args()
    errors=[]
    weights_compared=0
    checkpoint=ROOT/'models/hybrid_2d/best_hybrid_checkpoint.h5'
    hybrid=load_hybrid(checkpoint,device='cpu')
    # Compare every learned array with the original H5 group after loading;
    # layer-count compatibility alone cannot establish complete weight loading.
    with h5py.File(checkpoint,'r') as h5:
        group=h5['model_weights']
        for layer in hybrid.layers:
            values=layer.get_weights()
            if not values:
                continue
            if layer.name not in group:
                errors.append(f'Missing H5 layer {layer.name}')
                continue
            saved=group[layer.name]
            names=saved.attrs['weight_names']
            if len(names)!=len(values):
                errors.append(f'Weight count mismatch {layer.name}')
                continue
            for name,actual in zip(names,values):
                if isinstance(name,bytes):
                    name=name.decode()
                expected=saved[name][()]
                if not np.array_equal(expected,actual):
                    errors.append(f'Weight contents differ {name}')
                weights_compared+=1
    with (args.output/'predictions.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    for row in rows:
        directory=args.output/row['result_folder']
        source=ROOT/'output/image_audit/png'/row['png']
        with Image.open(source) as image:
            original=np.asarray(image.convert('RGB'))
        with Image.open(directory/'original.png') as image:
            if not np.array_equal(original,np.asarray(image)):
                errors.append(f'Original pixel mismatch {row["png"]}')
        masks={}
        for filename in ['liver_mask.png','lesion_mask.png','labels.png']:
            with Image.open(directory/filename) as image:
                a=np.asarray(image)
            if a.shape!=original.shape[:2]:
                errors.append(f'Geometry mismatch {directory.name}/{filename}')
            allowed={0,1,2} if filename=='labels.png' else {0,255}
            if a.dtype!=np.uint8 or not set(np.unique(a))<=allowed:
                errors.append(f'Invalid mask encoding {directory.name}/{filename}')
            masks[filename]=a
        liver=masks['liver_mask.png']>0
        lesion=masks['lesion_mask.png']>0
        if int(liver.sum())!=int(row['liver_pixels']) or int(lesion.sum())!=int(row['candidate_lesion_pixels']):
            errors.append(f'CSV count mismatch {directory.name}')
        expected=liver.astype(np.uint8)
        expected[lesion]=2
        if not np.array_equal(expected,masks['labels.png']):
            errors.append(f'Combined labels mismatch {directory.name}')
        with Image.open(directory/'overlay.png') as image:
            if image.size!=(original.shape[1],original.shape[0]):
                errors.append(f'Overlay geometry mismatch {directory.name}')
    with (ROOT/'output/image_audit/files.csv').open(encoding='utf-8-sig',newline='') as stream:
        sources=list(csv.DictReader(stream))
    source_root=Path(json.loads((ROOT/'output/image_audit/summary.json').read_text(encoding='utf-8'))['source_directory'])
    for row in sources:
        with (source_root/row['source']).open('rb') as stream:
            digest=hashlib.file_digest(stream,'sha256').hexdigest()
        if digest!=row['sha256']:
            errors.append(f'Input file changed: {row["source"]}')
    result=dict(hybrid_learned_arrays_compared=weights_compared,checked_result_images=len(rows),
                checked_unchanged_source_files=len(sources),errors=errors,passed=not errors,
                scope='Checks implementation, complete weight loading, file integrity and geometry; does not establish segmentation accuracy.')
    args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True,indent=2),flush=True)
    if errors:
        raise SystemExit(1)


if __name__=='__main__':
    main()
