"""Run actual102 HL smoke with controlled telemetry; formal gate remains closed."""
from pathlib import Path
import json,os,sys,time,subprocess,signal
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/four_site_forecast_102_20261023'
assert not OUT.exists();OUT.mkdir()
(OUT/'QA_ONLY.json').write_text(json.dumps(dict(mode='forced_pause_smoke',synthetic_telemetry=True,formal_gate='CLOSED')))
def dump(p,v):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(v));os.replace(q,p)
def memory(mib):dump(OUT/'host_memory.json',dict(updated_unix=time.time(),available_bytes=mib*1024**2,pid=os.getpid(),synthetic_test=True))
memory(4096)
env=dict(os.environ,FORECAST097_SITE='HL',FORECAST097_SEED='0',FORECAST097_SMOKE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
events=[];forced=False;paused_at=None
with (OUT/'qa_launcher_worker.log').open('w') as log:
    p=subprocess.Popen([sys.executable,str(ROOT/'scripts/run_four_site_forecast_102.py')],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);start=time.monotonic()
    try:
        while p.poll() is None:
            assert time.monotonic()-start<1200,'QA deadline'
            progress=OUT/'HL/smoke_seed0/training_progress.json'
            if not forced and progress.exists() and json.loads(progress.read_text())['num_timesteps']>=576:
                forced=True;events.append(dict(event='memory_pressure_injected',seconds=time.monotonic()-start))
            state=OUT/'HL/smoke_seed0/pause_train.json'
            value=json.loads(state.read_text()) if state.exists() else {}
            if forced and paused_at is None and value.get('paused'):
                paused_at=time.monotonic();events.append(dict(event='worker_paused',seconds=paused_at-start))
            low=forced and (paused_at is None or time.monotonic()-paused_at<2)
            memory(100 if low else 4096)
            dump(OUT/'qa_events.json',events)
            time.sleep(1)
        assert p.returncode==0,'Real102 smoke failed; inspect logs'
    finally:
        if p.poll() is None:os.killpg(p.pid,signal.SIGKILL);p.wait()
folder=OUT/'HL/smoke_seed0'
assert forced and paused_at is not None
pause=json.loads((folder/'pause_train.json').read_text());assert not pause['paused'] and pause['paused_seconds']>=60
assert json.loads((folder/'result.json').read_text())['status']=='passed_technical_smoke'
assert json.loads((folder/'training_log_gate.json').read_text())['rows']==2016
assert json.loads((folder/'protected_files_check.json').read_text())['unchanged']
result=dict(status='passed',actual_production_runner=True,forced_pause_seconds=pause['paused_seconds'],training_rows=2016,evaluations=3,formal_gate='CLOSED',formal_training_launched=False)
dump(OUT/'qa_result.json',result);print(json.dumps(result))
