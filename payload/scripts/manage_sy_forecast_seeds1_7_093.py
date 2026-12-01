from pathlib import Path
import os,sys,json,subprocess,time,traceback,hashlib,csv,statistics,shutil
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/sy_forecast_seeds1_7_093_20261022'
RUNNER=ROOT/'scripts/run_sy_forecast_seed_extension_093.py'
def dump(name,obj):(OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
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
  while child.poll() is None:
   if time.monotonic()-START>18*3600 or sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>8*1024**3:
    import signal
    os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=10)
    raise RuntimeError('Batch time/output guard')
   time.sleep(5)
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
try:
 OUT.mkdir(exist_ok=False)
 import psutil,zipfile
 assert psutil.virtual_memory().available>=4*1024**3
 assert shutil.disk_usage(OUT).free>=8*1024**3
 seed0=ROOT/'results/sy_forecast_seed0_100k_091_20261022'
 assert json.loads((seed0/'result.json').read_text())['status']=='completed_100k_and_40_evaluations'
 assert json.loads((seed0/'protected_files_check.json').read_text())['unchanged']
 manifests=[]
 for seed in range(1,8):
  base=ROOT/f'benchmark_results/231_sy_seed{seed}_sya_originIC_expanded_action_maskableppo_seed{seed}_extension'
  model=base/f'models/SYA/SYA_half_split_stress_aware_maskableppo_seed{seed}_ckpt100000.zip'
  with zipfile.ZipFile(model) as z:meta=json.loads(z.read('data'))
  assert meta['num_timesteps']==100000 and meta['_n_updates']==3470 and meta['seed']==seed
  manifests.append(dict(seed=seed,baseline_model=str(model.relative_to(ROOT)),sha256=sha(model),training_steps=meta['num_timesteps'],year_log_sha256=sha(base/'logs/032_22_SYA_training_year_switch_log.csv'),baseline_summary_sha256=sha(base/'evaluation/032_22_checkpoint_validation_summary.csv')))
 dump('source_manifest.json',dict(runner_sha256=sha(RUNNER),batch_script_sha256=sha(Path(__file__)),prompt_sha256=sha(ROOT/'prompts/2026-10-22_093_sy_forecast_seeds1_7.md'),seed0_model=str((seed0/'forecast_seed0_ckpt100000.zip').relative_to(ROOT)),seed0_model_sha256=sha(seed0/'forecast_seed0_ckpt100000.zip'),baselines=manifests))
 dump('batch_status.json',dict(status='smoke',current_seed=1,completed_seeds=[],total_new_seeds=7,pid=os.getpid()))
 launch(1,True)
 for seed in range(1,8):
  dump('batch_status.json',dict(status='running',current_seed=seed,completed_seeds=list(range(1,seed)),total_new_seeds=7,pid=os.getpid()))
  launch(seed)
 aggregate()
 dump('batch_status.json',dict(status='completed',completed_seeds=list(range(1,8)),total_new_seeds=7))
 dump('result.json',dict(status='completed',new_training_runs=7,new_formal_evaluations=280,seed0_reused=True))
except Exception:
 OUT.mkdir(exist_ok=True,parents=True)
 dump('FAILED.json',dict(traceback=traceback.format_exc()))
 dump('batch_status.json',dict(status='failed'));raise
