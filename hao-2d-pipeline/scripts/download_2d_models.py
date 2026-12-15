"""Fetch the exact public 2D checkpoints used by automatic_2d.py."""
from pathlib import Path
import hashlib
import json
import requests

ROOT=Path(__file__).resolve().parents[1]
MODELS=[
    dict(folder='monai_2d',repo='ShankarOmmi/Liver-Segmentation',
         revision='2541cdee699e7690d292d3f76cad87d0dee20a90',file='model.pth',
         sha256='725eaf9faef19a72f593a6db40a00979218c224db98538c1d261507865fa3eba'),
    dict(folder='hybrid_2d',repo='siddharth02022002/liver-detector-final',
         revision='c8f0957a4873867eee0f551a65abf8cff563bd2d',file='best_hybrid_checkpoint.h5',
         sha256='c33d8f4c5f123c19c2b652a01bb8c4f2ff4418d0c634a592c0833d894244d7f1'),
]


def main():
    for item in MODELS:
        directory=ROOT/'models'/item['folder']
        directory.mkdir(parents=True,exist_ok=True)
        path=directory/item['file']
        if path.exists():
            with path.open('rb') as stream:
                current=hashlib.file_digest(stream,'sha256').hexdigest()
            if current==item['sha256']:
                print(f"Already verified: {item['folder']}",flush=True)
                continue
            raise RuntimeError(f'Existing checkpoint has unexpected contents: {path}')
        url=f"https://huggingface.co/spaces/{item['repo']}/resolve/{item['revision']}/{item['file']}"
        temporary=path.with_suffix(path.suffix+'.part')
        with requests.get(url,stream=True,timeout=(20,90)) as response:
            response.raise_for_status()
            with temporary.open('wb') as stream:
                for block in response.iter_content(1024*1024):
                    stream.write(block)
        with temporary.open('rb') as stream:
            actual=hashlib.file_digest(stream,'sha256').hexdigest()
        if actual!=item['sha256']:
            raise RuntimeError('Downloaded checkpoint SHA256 mismatch')
        temporary.replace(path)
        (directory/'provenance.json').write_text(json.dumps({k:item[k] for k in ['repo','revision','sha256']},indent=2),encoding='utf-8')
        print(f"Downloaded and verified: {item['folder']}",flush=True)


if __name__=='__main__':
    main()
