"""Run only interrupted DDQN seed 2 anew; preserve all 134 outputs."""
from pathlib import Path
import hashlib, json, os, subprocess, threading, time, traceback
import psutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/double_dqn_100k_134_20261028/attempt02'
TAG = 'ddqn_seed2_restart01'
FOLDER = OUT / TAG

def dump(path, value):
    temp = path.with_suffix(path.suffix + '.tmp135')
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temp.replace(path)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    assert not FOLDER.exists(), 'Refuse to overwrite an existing restart'
    assert not (OUT/'FAILED.json').exists(), 'Unexpected effective queue failure'
    assert all(json.loads((OUT/f'ddqn_seed{s}'/'result.json').read_text())['status']=='passed' for s in (0,1))
    assert psutil.virtual_memory().available >= 1.25*1024**3, 'Insufficient free memory for restart'
    FOLDER.mkdir()
    protected = [ROOT/'scripts/run_double_dqn_100k_134.py', ROOT/'src/strict_double_dqn_132.py',
                 OUT/'ddqn_seed0/final_model.pt', OUT/'ddqn_seed1/final_model.pt']
    before = {str(p.relative_to(ROOT)):sha(p) for p in protected}
    dump(FOLDER/'protected_before.json', before)
    dump(FOLDER/'restart_provenance.json', {'reason':'host reboot', 'original_tag':'ddqn_seed2',
         'original_last_steps':44496, 'restart_mode':'from scratch', 'budget':100080,
         'exact_checkpoint_resume':False, 'source_checkpoint_retained':True})
    stop = threading.Event()
    def telemetry():
        while not stop.is_set():
            try: dump(OUT/'host_memory.json', {'updated_unix':time.time(),
                'available_bytes':psutil.virtual_memory().available,'pid':os.getpid(),
                'monitor':'restart135'})
            except PermissionError: pass
            stop.wait(2)
    thread=threading.Thread(target=telemetry, daemon=True);thread.start()
    try:
        cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1',
             '-e','MKL_NUM_THREADS=1','-w','/workspace','nifty_taussig',
             '/opt/gym_dssat_pdi/bin/python','scripts/run_double_dqn_100k_134.py',
             '--worker','ddqn','2','100080',TAG]
        with (FOLDER/'worker.log').open('x') as log:
            proc=subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        assert proc.returncode==0, f'Worker exit {proc.returncode}'
        result=json.loads((FOLDER/'result.json').read_text())
        assert result['status']=='passed' and result['budget']==100080 and len(result['evaluations'])==10
        dump(FOLDER/'restart_completed.json', {'status':'completed', 'tag':TAG,
             'training_steps':100080, 'evaluation_years':list(range(2014,2024))})
    except BaseException:
        dump(FOLDER/'FAILED_restart.json', {'traceback':traceback.format_exc()})
        raise
    finally:
        stop.set();thread.join(timeout=3)
        after={str(p.relative_to(ROOT)):sha(p) for p in protected}
        dump(FOLDER/'protected_files_check.json', {'unchanged':before==after})
        assert before==after

if __name__=='__main__': main()
