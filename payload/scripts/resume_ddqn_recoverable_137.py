"""Resume 136 seed2 from its verified episode-boundary package, once only."""
from pathlib import Path
import hashlib, json, os, psutil, shutil, subprocess, threading, time, traceback

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/double_dqn_recoverable_136_20261028'
SOURCE=OUT/'seed2';FOLDER=OUT/'seed2_resume01'
def dump(path,value):
    tmp=path.with_name(path.name+'.tmp137');tmp.write_text(json.dumps(value,indent=2),encoding='utf-8');tmp.replace(path)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    assert not FOLDER.exists(), 'Refuse overwrite/retry'
    manifest=json.loads((SOURCE/'recovery_manifest.json').read_text())
    assert manifest['episode_boundary'] and 0<manifest['step']<100080
    assert sha(SOURCE/'recovery_latest.pt')==manifest['package_sha256']
    FOLDER.mkdir();shutil.copy2(SOURCE/'recovery_latest.pt',FOLDER/'recovery_latest.pt')
    assert sha(FOLDER/'recovery_latest.pt')==manifest['package_sha256']
    dump(FOLDER/'source_recovery_manifest.json',manifest)
    stop=threading.Event()
    def telemetry():
        while not stop.is_set():
            try:dump(OUT/'host_memory.json',dict(updated_unix=time.time(),available_bytes=psutil.virtual_memory().available,pid=os.getpid(),monitor='resume137'))
            except PermissionError:pass
            stop.wait(2)
    thread=threading.Thread(target=telemetry,daemon=True);thread.start()
    try:
        healthy=None
        while True:
            now=time.monotonic();free=psutil.virtual_memory().available
            if free>=1.25*1024**3:
                if healthy is None:healthy=now
                if now-healthy>=30:break
            else:healthy=None
            time.sleep(2)
        cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1',
             '-e','MKL_NUM_THREADS=1','-e','DDQN136_SMOKE=0','-w','/workspace','nifty_taussig',
             '/opt/gym_dssat_pdi/bin/python','scripts/run_ddqn_recoverable_136.py','--resume']
        with (FOLDER/'worker.log').open('x') as log:proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        assert proc.returncode==0,('worker_exit',proc.returncode)
        result=json.loads((FOLDER/'result.json').read_text())
        assert result['status']=='passed' and len(result['evaluations'])==10
        dump(FOLDER/'resume_completed.json',dict(status='completed',source_step=manifest['step'],final_step=100080,evaluations=10))
    except BaseException:
        dump(FOLDER/'FAILED_resume.json',dict(traceback=traceback.format_exc()))
        raise
    finally:
        stop.set();thread.join(timeout=3)

if __name__=='__main__':main()
