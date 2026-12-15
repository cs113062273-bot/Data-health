"""Verify v2 artifacts, split integrity, independent CPU reload, and GPU restoration."""
import csv,json,subprocess,sys
from pathlib import Path
import numpy as np
from PIL import Image
import psutil,torch
import improve_review_model as m
import finalize_review_improvement as f
from train_review_unet import ROOT,sha,dump

def main():
    torch.set_num_threads(4);out=m.STUDY;recipe=json.loads((out/'deployment_model.json').read_text(encoding='utf-8'))
    compare=json.loads((out/'comparison.json').read_text(encoding='utf-8'));selection=json.loads((out/'selection_frozen.json').read_text(encoding='utf-8'))
    protocol=json.loads((out/'refit_protocol_frozen.json').read_text(encoding='utf-8'))
    assert sha(out/'selection_frozen.json')==recipe['selection_sha256']==compare['selection_sha256']==protocol['selection_sha256']
    assert sha(out/'deployment_model.json')==compare['deployment_sha256']
    assert selection['frozen_utc']<=protocol['started_utc']<=recipe['completed_utc']<=compare['evaluated_utc']
    assert abs(sum(x['weight'] for x in recipe['members'])-1)<1e-8
    rows=m.get_rows();train={r['patient'] for r in rows if r['split'] in ['train','val']};test={r['patient'] for r in rows if r['split']=='test'}
    assert len(train)==146 and len(test)==27 and not train&test
    audit=json.loads((m.DATA/'dataset_audit.json').read_text(encoding='utf-8'));assert sha(ROOT/'hcc_review_answers.csv')==audit['review_csv_sha256']
    old=json.loads((m.DATA/'metrics.json').read_text(encoding='utf-8'));assert sha(m.DATA/'best_model.pt')==old['model_sha256']
    for r in rows:
        assert sha(ROOT/r['source'])==r['source_sha256'] and sha(ROOT/r['native_source'])==r['native_source_sha256']
        assert sha(m.DATA/r['reference'])==r['reference_sha256']
    for member in recipe['members']:
        ck=torch.load(member['checkpoint'],map_location='cpu',weights_only=False);assert sha(member['checkpoint'])==member['checkpoint_sha256']
        assert all(torch.isfinite(v).all() for v in ck['state_dict'].values())
        if member['refit']:assert set(ck['refit_plan']['patient_ids'])==train
    tr=m.get_rows('test');ps=f.predict_rows(recipe,tr,torch.device('cpu'));ys=m.targets_eval(tr)
    cpu=m.scores(ps,ys,recipe['threshold'],recipe['min_area']);error=abs(cpu['positive_dice']-compare['refit_146_patient_deployment_test']['positive_dice'])
    assert error<.005,(error,cpu)
    stored=np.load(out/'test_probabilities.npy');mae=float(np.abs(stored-ps).mean())
    assert mae<.01,mae
    csvrows=list(csv.DictReader((out/'all_predictions/predictions.csv').open(encoding='utf-8-sig')))
    assert len(csvrows)==919 and len({r['source'] for r in csvrows})==919
    grids=np.load(out/'all_predictions/ensemble_grid_probabilities.npy',mmap_mode='r');assert grids.shape==(919,256,256) and np.isfinite(grids).all()
    for r in csvrows:
        p=out/'all_predictions'/r['result_folder'];mask=np.array(Image.open(p/'tumor_region_mask.png'));prob=np.load(p/'tumor_region_probability.npy')
        assert mask.shape==prob.shape==(int(r['height']),int(r['width']))
        assert set(np.unique(mask))<={0,255} and np.isfinite(prob).all() and prob.min()>=0 and prob.max()<=1
        assert int((mask>0).sum())==int(r['predicted_region_pixels'])
    leases=[]
    for p in sorted(out.glob('lease_*/gpu_lease.json')):
        lease=json.loads(p.read_text(encoding='utf-8'));assert lease['status']=='restored' and not lease['resume_errors'],p
        statuses=[]
        for r in lease['processes']:
            if not r.get('suspended'):continue
            try:
                proc=psutil.Process(r['pid'])
                if proc.create_time()==r['create_time']:assert proc.status()!=psutil.STATUS_STOPPED
                statuses.append(dict(pid=r['pid'],status=proc.status()))
            except psutil.NoSuchProcess:statuses.append(dict(pid=r['pid'],status='exited after restoration'))
        leases.append(dict(file=str(p.relative_to(out)),status=lease['status'],processes=statuses))
    bundle=out/'model_bundle';portable=json.loads((bundle/'deployment_model.json').read_text(encoding='utf-8'))
    for member in portable['members']:assert sha(bundle/member['checkpoint'])==member['checkpoint_sha256']
    # Exercise the actual exported scripts/relative model paths, with no review data dependency.
    sample=ROOT/tr[0]['native_source'];smoke=out/'portable_smoke_test'
    child=subprocess.run([sys.executable,'-X','utf8','scripts/predict_improved_review.py','--recipe','deployment_model.json',
        '--input',str(sample),'--output',str(smoke),'--device','cpu'],cwd=bundle,capture_output=True,text=True,encoding='utf-8',timeout=180)
    assert child.returncode==0,child.stdout+'\n'+child.stderr
    exported=np.load(smoke/sample.stem/'tumor_region_probability.npy').astype(np.float32)
    batch=np.load(out/'all_predictions'/sample.stem/'tumor_region_probability.npy').astype(np.float32)
    portable_mae=float(np.abs(exported-batch).mean());assert portable_mae<.01,portable_mae
    aa=np.asarray(Image.open(smoke/sample.stem/'tumor_region_mask.png'))>0;bb=np.asarray(Image.open(out/'all_predictions'/sample.stem/'tumor_region_mask.png'))>0
    portable_dice=float(2*(aa&bb).sum()/(aa.sum()+bb.sum())) if aa.any() or bb.any() else 1.
    assert portable_dice>.95,portable_dice
    result=dict(status='passed',train_patients=146,test_patients=27,no_patient_overlap=True,original_csv_images_masks_and_v1_checkpoint_unchanged=True,
        selection_and_refit_frozen_before_test_comparison=True,model_parameters_finite=True,prediction_files_verified=919,
        reloaded_cpu_positive_test_dice=cpu['positive_dice'],cpu_vs_cuda_positive_macro_dice_difference=error,cpu_vs_cuda_probability_mean_absolute_difference=mae,
        portable_model_hashes_valid=True,portable_cli_cpu_vs_batch_cuda_probability_mae=portable_mae,
        portable_cli_cpu_vs_batch_cuda_mask_dice=portable_dice,gpu_leases=leases)
    dump(out/'verification.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
