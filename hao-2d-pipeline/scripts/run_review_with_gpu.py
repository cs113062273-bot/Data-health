"""Temporarily suspend the authorized NLP GPU job; always resume after HCC training."""
import json, subprocess, sys, time
from pathlib import Path
from datetime import datetime, timezone
import psutil

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/physician_review_unet_v1'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    candidates=[]
    for p in psutil.process_iter(['pid','cmdline','create_time','name']):
        try:
            cmd=p.info['cmdline'] or []
            if not any(Path(a).name in ['persistent_optimization.py','train_verifier2.py'] for a in cmd):continue
            if Path(p.cwd()).name!='hw3' or '自然語言處理' not in p.cwd():continue
            candidates.append((p,dict(pid=p.pid,create_time=p.create_time(),cmdline=cmd,cwd=p.cwd(),prior_status=p.status())))
        except (psutil.NoSuchProcess,psutil.AccessDenied):continue
    # Freeze dispatchers before workers, preventing a new worker from appearing.
    candidates.sort(key=lambda item:any(Path(a).name=='train_verifier2.py' for a in item[1]['cmdline']))
    record=dict(started_utc=datetime.now(timezone.utc).isoformat(),method='Windows process suspension; CUDA allocations retained; no job termination',
                processes=[r for p,r in candidates],status='preparing',resumed=[])
    def save():
        (OUT/'gpu_lease.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    save();suspended=[]
    try:
        for p,r in candidates:
            if r['prior_status']==psutil.STATUS_STOPPED:continue
            try:p.suspend();suspended.append((p,r));r['suspended']=True;save()
            except psutil.NoSuchProcess:r['exited_before_suspend']=True;save()
        record['status']='training';save()
        with (OUT/'train.log').open('a',encoding='utf-8',buffering=1) as log:
            result=subprocess.run([sys.executable,'-X','utf8','-u',str(ROOT/'scripts/train_review_unet.py'),*sys.argv[1:]],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=7200)
        record['train_exit_code']=result.returncode
    finally:
        errors=[]
        for p,r in reversed(suspended):
            try:
                if p.create_time()!=r['create_time']:raise RuntimeError('PID identity changed')
                p.resume();record['resumed'].append(p.pid)
            except psutil.NoSuchProcess:record['resumed'].append(dict(pid=p.pid,already_exited=True))
            except Exception as exc:errors.append(dict(pid=p.pid,error=str(exc)))
        record['resume_errors']=errors;record['finished_utc']=datetime.now(timezone.utc).isoformat();record['status']='restored' if not errors else 'restore_error';save()
        print(json.dumps(record,ensure_ascii=False),flush=True)
    if record.get('train_exit_code',1):raise SystemExit(record.get('train_exit_code',1))

if __name__=='__main__':main()
