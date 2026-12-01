"""Memory-gated smoke then one recoverable SY DDQN seed-2 formal run."""
from pathlib import Path
import hashlib, json, os, psutil, subprocess, threading, time, traceback

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/double_dqn_recoverable_136_20261028'

def dump(path,value):
    temp=path.with_name(path.name+'.tmp136')
    temp.write_text(json.dumps(value,indent=2),encoding='utf-8');temp.replace(path)

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def wait_memory():
    healthy=None
    while True:
        now=time.monotonic();available=psutil.virtual_memory().available
        if available>=1.25*1024**3:
            if healthy is None:healthy=now
            if now-healthy>=30:return
        else:healthy=None
        time.sleep(2)

def main():
    assert not OUT.exists(), 'Refuse overwrite of recoverable experiment'
    assert not (ROOT/'results/double_dqn_100k_134_20261028/attempt02/ddqn_seed2_restart01/restart_completed.json').exists()
    OUT.mkdir();stop=threading.Event()
    protected=[ROOT/'scripts/run_double_dqn_100k_134.py',ROOT/'src/strict_double_dqn_132.py',
        ROOT/'results/double_dqn_100k_134_20261028/attempt02/ddqn_seed0/final_model.pt',
        ROOT/'results/double_dqn_100k_134_20261028/attempt02/ddqn_seed1/final_model.pt']
    before={str(p.relative_to(ROOT)):sha(p) for p in protected}
    dump(OUT/'protected_before.json',before)
    def telemetry():
        while not stop.is_set():
            try:dump(OUT/'host_memory.json',dict(updated_unix=time.time(),available_bytes=psutil.virtual_memory().available,pid=os.getpid()))
            except PermissionError:pass
            stop.wait(2)
    thread=threading.Thread(target=telemetry,daemon=True);thread.start()
    try:
        for tag,smoke in [('smoke',True),('seed2',False)]:
            dump(OUT/'manager_status.json',dict(stage='waiting_memory',tag=tag))
            wait_memory()
            folder=OUT/tag;folder.mkdir()
            dump(OUT/'manager_status.json',dict(stage='running',tag=tag))
            cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1',
                '-e','MKL_NUM_THREADS=1','-e',f'DDQN136_SMOKE={int(smoke)}',
                '-w','/workspace','nifty_taussig','/opt/gym_dssat_pdi/bin/python',
                'scripts/run_ddqn_recoverable_136.py']
            with (folder/'worker.log').open('x') as log:result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
            assert result.returncode==0,(tag,result.returncode)
            value=json.loads((folder/'result.json').read_text())
            assert value['status']=='passed' and len(value['evaluations'])==(1 if smoke else 10)
            manifest=json.loads((folder/'recovery_manifest.json').read_text())
            assert manifest['episode_boundary'] and manifest['step']>0
            assert sha(folder/'recovery_latest.pt')==manifest['package_sha256']
            dump(OUT/f'{tag}_gate.json',dict(status='passed',recovery_step=manifest['step'],evals=len(value['evaluations'])))
        dump(OUT/'result.json',dict(status='completed',seed=2,budget=100080,eval_years=list(range(2014,2024))))
    except BaseException:
        dump(OUT/'FAILED.json',dict(traceback=traceback.format_exc()))
        raise
    finally:
        stop.set();thread.join(timeout=3)
        after={str(p.relative_to(ROOT)):sha(p) for p in protected}
        dump(OUT/'protected_files_check.json',dict(unchanged=before==after))
        assert before==after

if __name__=='__main__':main()
