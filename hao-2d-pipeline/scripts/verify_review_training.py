"""Audit the completed run, including an independent CPU model reload and inference."""
import csv,json
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
import psutil,torch
from torch.utils.data import DataLoader
from train_review_unet import ROOT,ReviewUNet,ReviewDataset,predict,metric_rows,aggregate,sha,dump

def main():
    out=ROOT/'output/physician_review_unet_v1';torch.set_num_threads(4)
    rows=json.loads((out/'dataset_manifest.json').read_text(encoding='utf-8'))
    metrics=json.loads((out/'metrics.json').read_text(encoding='utf-8'))
    cfg=json.loads((out/'config.json').read_text(encoding='utf-8'))
    sets={s:{r['patient'] for r in rows if r['split']==s} for s in ['train','val','test']}
    assert not sets['train']&sets['val'] and not sets['train']&sets['test'] and not sets['val']&sets['test']
    assert 81 not in set.union(*sets.values()) and 202 not in set.union(*sets.values())
    assert len(set.union(*sets.values()))==173 and len(rows)==174
    for r in rows:
        assert sha(ROOT/r['source'])==r['source_sha256']
        assert sha(ROOT/r['native_source'])==r['native_source_sha256']
        assert sha(out/r['reference'])==r['reference_sha256']
        mask=np.array(Image.open(out/r['reference']));assert set(np.unique(mask))<={0,255}
        assert mask.shape==(r['height'],r['width'])
    ck=torch.load(out/'best_model.pt',map_location='cpu',weights_only=False)
    assert ck['epoch']==metrics['best_epoch'] and ck['threshold']==metrics['threshold']
    assert sha(out/'best_model.pt')==metrics['model_sha256']
    model=ReviewUNet(cfg['base']);model.load_state_dict(ck['state_dict'])
    torch.manual_seed(cfg['seed']);initial=ReviewUNet(cfg['base'])
    max_weight_change=float((model.enc[0][0].weight-initial.enc[0][0].weight).detach().abs().max())
    assert max_weight_change>1e-5,'Weights did not change from seeded initialization'
    rr=[r for r in rows if r['split']=='test'];ds=ReviewDataset(rr,out,cfg['size'])
    ps,ys=predict(model,DataLoader(ds,batch_size=2),torch.device('cpu'))
    reproduced=aggregate(metric_rows(ps,ys,rr,ck['threshold']))
    error=abs(reproduced['positive_macro_dice']-metrics['test']['positive_macro_dice'])
    assert error<.002,(reproduced,metrics['test'])
    allrows=list(csv.DictReader((out/'all_predictions/predictions.csv').open(encoding='utf-8-sig')))
    assert len(allrows)==919 and len({r['source'] for r in allrows})==919
    for r in allrows:
        target=out/'all_predictions'/r['result_folder'];mask=np.array(Image.open(target/'tumor_region_mask.png'))
        prob=np.load(target/'tumor_region_probability.npy')
        assert mask.shape==prob.shape==(int(r['height']),int(r['width']))
        assert set(np.unique(mask))<={0,255} and np.isfinite(prob).all() and prob.min()>=0 and prob.max()<=1
        assert int((mask>0).sum())==int(r['predicted_region_pixels'])
    lease=json.loads((out/'gpu_lease.json').read_text(encoding='utf-8'));assert lease['status']=='restored' and not lease['resume_errors']
    statuses=[]
    for r in lease['processes']:
        if r.get('suspended'):
            p=psutil.Process(r['pid']);assert p.create_time()==r['create_time'] and p.status()!=psutil.STATUS_STOPPED
            statuses.append(dict(pid=p.pid,status=p.status()))
    result=dict(status='passed',patients=173,annotated_images=174,batch_prediction_images=919,
        no_patient_overlap=True,source_and_reference_hashes_valid=True,all_prediction_shapes_and_ranges_valid=True,
        first_conv_max_change_from_initialization=max_weight_change,cpu_reloaded_test_positive_macro_dice=reproduced['positive_macro_dice'],
        cuda_vs_cpu_macro_dice_absolute_difference=error,gpu_jobs_restored=statuses)
    dump(out/'verification.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
