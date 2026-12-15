"""Run an arbitrary local HCC job while temporarily suspending the authorized NLP job."""
import argparse,json,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
import psutil
from filelock import FileLock
ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--timeout',type=int,default=14400)
    ap.add_argument('command',nargs=argparse.REMAINDER);args=ap.parse_args()
    command=args.command[1:] if args.command and args.command[0]=='--' else args.command
    if not command:raise ValueError('Missing command')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);candidates=[]
    for p in psutil.process_iter(['cmdline']):
        try:
            cmd=p.info['cmdline'] or []
            if any(Path(a).name in ['persistent_optimization.py','train_verifier2.py'] for a in cmd) and Path(p.cwd()).name=='hw3' and '自然語言處理' in p.cwd():
                candidates.append((p,dict(pid=p.pid,create_time=p.create_time(),cmdline=cmd,cwd=p.cwd(),prior_status=p.status())))
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    candidates.sort(key=lambda v:any(Path(a).name=='train_verifier2.py' for a in v[1]['cmdline']))
    record=dict(started_utc=datetime.now(timezone.utc).isoformat(),method='Suspend authorized NLP processes, preserve their CUDA allocations; resume in finally',
        processes=[r for p,r in candidates],command=command,status='preparing',resumed=[])
    def save():(out/'gpu_lease.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    save();suspended=[]
    try:
        for p,r in candidates:
            if r['prior_status']==psutil.STATUS_STOPPED:continue
            try:p.suspend();suspended.append((p,r));r['suspended']=True;save()
            except psutil.NoSuchProcess:r['already_exited']=True;save()
        record['status']='running';save()
        with (out/'console.log').open('a',encoding='utf-8',buffering=1) as log:
            child=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=args.timeout)
        record['exit_code']=child.returncode
    finally:
        errors=[]
        for p,r in reversed(suspended):
            try:
                if p.create_time()!=r['create_time']:raise RuntimeError('PID identity changed')
                p.resume();record['resumed'].append(p.pid)
            except psutil.NoSuchProcess:record['resumed'].append(dict(pid=p.pid,already_exited=True))
            except Exception as e:errors.append(dict(pid=p.pid,error=repr(e)))
        record.update(resume_errors=errors,status='restored' if not errors else 'restore_error',finished_utc=datetime.now(timezone.utc).isoformat());save()
        print(json.dumps({k:record.get(k) for k in ['status','exit_code','resumed','resume_errors']}),flush=True)
    raise SystemExit(record.get('exit_code',1))

if __name__=='__main__':
    with FileLock(str(ROOT/'output/hcc_gpu_command.lock'),timeout=0):main()
