from pathlib import Path
import os,sys,json,subprocess,time,traceback,hashlib,csv,statistics,shutil
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/sy_forecast_seeds1_7_093_20261022'
RUNNER=ROOT/'scripts/run_sy_forecast_seed_extension_094.py'
sys.path.insert(0,str(ROOT/'src'))
from sy_forecast_disk_guard_094 import directory_bytes
CONTROL=OUT/'control_094'
def dump(name,obj):(CONTROL/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(262144),b''):h.update(b)
 return h.hexdigest()
def launch(seed,smoke=False):
 env=dict(os.environ,SY_FORECAST_SEED=str(seed),SY_FORECAST_SMOKE='1' if smoke else '0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 folder=OUT/('smoke_seed1' if smoke else f'seed{seed}')
 assert not folder.exists(),'No overwrite or automatic resume'
 with (OUT/('smoke_manager.log' if smoke else f'seed{seed}_manager.log')).open('w') as log:
  child=subprocess.Popen([sys.executable,str(RUNNER)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  try:
   while child.poll() is None:
    if time.monotonic()-START>18*3600 or directory_bytes(OUT)>8*1024**3:
     raise RuntimeError('Batch time/output guard')
    time.sleep(5)
  except BaseException:
   import psutil
   try: owned=[*psutil.Process(child.pid).children(recursive=True),psutil.Process(child.pid)]
   except psutil.NoSuchProcess:owned=[]
   for proc in reversed(owned):
    try:proc.terminate()
    except psutil.NoSuchProcess:pass
   gone,alive=psutil.wait_procs(owned,timeout=5)
   for proc in alive:
    try:proc.kill()
    except psutil.NoSuchProcess:pass
   raise
 assert child.returncode==0,f'seed{seed} failed; batch stopped'
 result=json.loads((folder/'result.json').read_text())
 assert result['status']==('passed_technical_smoke' if smoke else 'completed_100k_and_40_evaluations')
 assert json.loads((folder/'protected_files_check.json').read_text())['unchanged']
def aggregate():
 rows=[];means=[]
 for seed in range(8):
  folder=ROOT/'results/sy_forecast_seed0_100k_091_20261022' if seed==0 else OUT/f'seed{seed}'
  values=json.loads((folder/'evaluation_summaries.json').read_text())
  selected=[r for r in values if r['checkpoint_step']==100000];assert len(selected)==10
  base=ROOT/'benchmark_results/046_10_sya_originIC_expanded_action_maskableppo/evaluation/046_10_checkpoint_validation_summary.csv' if seed==0 else ROOT/f'benchmark_results/231_sy_seed{seed}_sya_originIC_expanded_action_maskableppo_seed{seed}_extension/evaluation/032_22_checkpoint_validation_summary.csv'
  baseline=list(csv.DictReader(base.open(encoding='utf-8-sig',newline='')))
  for r in selected:
   b=[b for b in baseline if int(b['seed'])==seed and int(b['checkpoint_step'])==100000 and int(b['year'])==r['year']];assert len(b)==1;b=b[0]
   y=float(b['final_grnwt']);n=float(b['total_n'])
   rows.append(dict(seed=seed,year=r['year'],forecast_yield=r['yield_kg_ha'],baseline_yield=y,delta_yield=r['yield_kg_ha']-y,forecast_I=r['I'],baseline_I=float(b['total_irrigation']),forecast_N=r['N'],baseline_N=n,forecast_PFP_N=r['PFP_N'],baseline_PFP_N=None if n==0 else y/n,source_folder=str(folder.relative_to(ROOT))))
  sr=[r for r in rows if r['seed']==seed]
  means.append(dict(seed=seed,**{k:statistics.mean(r[k] for r in sr if r[k] is not None) if any(r[k] is not None for r in sr) else None for k in ['forecast_yield','baseline_yield','delta_yield','forecast_I','baseline_I','forecast_N','baseline_N','forecast_PFP_N','baseline_PFP_N']}))
 for name,data in [('main100k_seed_year_rows.csv',rows),('main100k_seed_means.csv',means)]:
  with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
   w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 dump('eight_seed_summary.json',dict(training_seeds=8,seed_year_rows=80,seed_level_statistics={k:dict(mean=statistics.mean(r[k] for r in means if r[k] is not None),sample_sd=statistics.stdev(r[k] for r in means if r[k] is not None)) for k in ['forecast_yield','baseline_yield','delta_yield','forecast_I','baseline_I','forecast_N','baseline_N','forecast_PFP_N','baseline_PFP_N']},note='Descriptive seed-level results; same seed numbers do not guarantee paired initialization; historical validation reused. No claim of causal information value.'))
START=time.monotonic()

def read_json(path):
    for _ in range(10):
        try:return json.loads(path.read_text(encoding='utf-8-sig'))
        except (FileNotFoundError,json.JSONDecodeError):time.sleep(1)
    raise RuntimeError(f'Unstable or missing state file:{path}')

def main():
    CONTROL.mkdir(exist_ok=False)
    import psutil
    manifest=read_json(OUT/'source_manifest.json')
    assert sha(ROOT/'scripts/run_sy_forecast_seed_extension_093.py')==manifest['runner_sha256']
    seed1=OUT/'seed1'
    pid=read_json(seed1/'manager_status.json')['pid']
    prior_failure=sha(OUT/'FAILED.json')
    snapshot={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'scripts/manage_sy_forecast_seeds1_7_093.py',ROOT/'scripts/run_sy_forecast_seed_extension_093.py',OUT/'FAILED.json',OUT/'source_manifest.json',OUT/'batch_status.json']}
    dump('provenance.json',dict(original_protected_sha256=snapshot,runner_sha256=sha(RUNNER),manager_sha256=sha(Path(__file__)),helper_sha256=sha(ROOT/'src/sy_forecast_disk_guard_094.py'),prompt_sha256=sha(ROOT/'prompts/2026-10-22_094_sy_forecast_scheduler_repair.md'),seed1_existing_pid=pid,seed1_restarted=False))
    dump('batch_status.json',dict(status='waiting_existing_seed1',current_seed=1,completed_seeds=[],total_new_seeds=7,pid=os.getpid(),original_scheduler_failed=True))
    def seed1_alive():
        try:return psutil.Process(pid).is_running() and 'run_sy_forecast_seed_extension_093.py' in ' '.join(psutil.Process(pid).cmdline())
        except psutil.NoSuchProcess:return False
    wait_start=time.monotonic()
    while seed1_alive():
        assert time.monotonic()-wait_start<8*3600,'Waiting seed1 timed out'
        assert not list(seed1.glob('FAILED*.json')),'Existing seed1 failed; do not rerun'
        time.sleep(5)
    assert not list(seed1.glob('FAILED*.json'))
    assert read_json(seed1/'result.json')['status']=='completed_100k_and_40_evaluations'
    assert read_json(seed1/'protected_files_check.json')['unchanged']
    assert len(read_json(seed1/'evaluation_summaries.json'))==40
    dump('seed1_adoption_gate.json',dict(status='passed',restarted=False,formal_evaluations=40))
    assert psutil.virtual_memory().available>=4*1024**3
    assert shutil.disk_usage(OUT).free>=8*1024**3
    for seed in range(2,8):
        for entry in manifest['baselines']:
            assert sha(ROOT/entry['baseline_model'])==entry['sha256']
        assert sha(ROOT/manifest['seed0_model'])==manifest['seed0_model_sha256']
        assert sha(OUT/'FAILED.json')==prior_failure
        assert all(sha(ROOT/p)==h for p,h in snapshot.items())
        dump('batch_status.json',dict(status='running',current_seed=seed,completed_seeds=list(range(1,seed)),total_new_seeds=7,pid=os.getpid(),seed1_reused_without_restart=True))
        launch(seed)
    aggregate()
    assert all(sha(ROOT/p)==h for p,h in snapshot.items())
    dump('protected_files_check.json',dict(unchanged=True,original_failure_preserved=True))
    dump('batch_status.json',dict(status='completed',completed_seeds=list(range(1,8)),total_new_seeds=7))
    dump('result.json',dict(status='completed',new_formal_evaluations_total=280,seed1_reused_without_restart=True,seed0_reused=True))

if __name__=='__main__':
    try:main()
    except Exception:
        if CONTROL.exists():
            dump('FAILED.json',dict(traceback=traceback.format_exc()))
            dump('batch_status.json',dict(status='failed'))
        raise
