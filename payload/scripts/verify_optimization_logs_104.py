"""Real2K metrics and noninterference test. No formal worker starts."""
from pathlib import Path
import os,sys,json,csv,time,subprocess,signal,zipfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/optimization_metrics_104_qa_20261023'
if len(sys.argv)>1:
    os.environ.update(FORECAST097_SITE='HL',FORECAST097_SEED='0',FORECAST097_SMOKE='1')
    source=ROOT/'scripts/run_four_site_forecast_104.py';text=source.read_text()
    text=text.replace("OUT=BATCH/SITE/('smoke_seed0' if SMOKE else f'seed{SEED}')","OUT=ROOT/'results/optimization_metrics_104_qa_20261023/train'")
    (OUT/'train').mkdir(exist_ok=False)
    # Controlled healthy telemetry for this bounded training-only test.
    text=text.replace("MemoryPause(BATCH/'host_memory.json'", "MemoryPause(OUT/'qa_telemetry.json'")
    (OUT/'train/qa_telemetry.json').write_text(json.dumps(dict(updated_unix=time.time(),available_bytes=4*1024**3)))
    ns={'__file__':str(source),'__name__':'metrics104qa'};exec(compile(text,str(source),'exec'),ns);ns['worker']('train');sys.exit(0)
OUT.mkdir(exist_ok=False)
with (OUT/'worker.log').open('w') as f:
    p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'worker'],stdout=f,stderr=subprocess.STDOUT,start_new_session=True);start=time.monotonic()
    try:
        while p.poll() is None:
            assert time.monotonic()-start<300
            telemetry=OUT/'train/qa_telemetry.json'
            if telemetry.exists():
                temp=telemetry.with_suffix('.tmp');temp.write_text(json.dumps(dict(updated_unix=time.time(),available_bytes=4*1024**3)));os.replace(temp,telemetry)
            time.sleep(1)
        assert p.returncode==0,'Metrics training failed; inspect worker.log'
    finally:
        if p.poll() is None:os.killpg(p.pid,signal.SIGKILL);p.wait()
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
q=rows(OUT/'train/ppo_optimization_metrics.csv')
assert len(q)==14 and [int(r['timesteps']) for r in q]==list(range(144,2017,144))
assert [int(r['n_updates']) for r in q]==list(range(5,71,5))
base=ROOT/'results/hl_pause_equivalence_099_20261023/control'
assert rows(OUT/'train/training_steps.csv')==rows(base/'training_steps.csv')
with zipfile.ZipFile(OUT/'train/forecast_seed0_final2016.zip') as a,zipfile.ZipFile(base/'forecast_seed0_final2016.zip') as b:
    assert all(a.read(n)==b.read(n) for n in ['policy.pth','policy.optimizer.pth'])
result=dict(status='passed',optimization_rows=14,last_timesteps=2016,last_n_updates=70,all_post_update_metrics_present=True,last_update_recorded=True,step_trajectory_exact=True,policy_and_optimizer_archive_bytes_exact=True,formal_training_launched=False)
(OUT/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
