"""YC additional historical seeds: fixed complete batch, serial CPU training."""
from pathlib import Path
import argparse,importlib.util,json,os,subprocess,sys,time,traceback,hashlib
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'2V02/results/yc_historical_seed8_15_20261101'
def write(name,data):
 OUT.mkdir(parents=True,exist_ok=True);(OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
def pilot():
 path=ROOT/'2V02/results/yc_random_weather_ppo/004_03/run_controlled_pilot.py'
 spec=importlib.util.spec_from_file_location('yc_frozen_pilot',path);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
 m.ROOT=ROOT;m.LOWIC_INPUT_ROOT=ROOT/'DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual';sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'src/055_yca_lowIC_site_transfer'));m.TASK_ROOT=OUT;m.TRAIN_ROOT=OUT/'training';m.SMOKE_ROOT=OUT/'smoke';m.EVAL_ROOT=OUT/'evaluation';m.EVAL_RUN_ROOT=OUT/'evaluation';m.MAX_PROCESS_TREE_RSS_MB=3000;m.SMOKE_TIMESTEPS=2000
 from yc_evaluation_resource_metrics_20261101 import install as install_resource_metrics
 install_resource_metrics(m)
 return m
def worker(stage,seed):
 import pandas as pd,numpy as np
 m=pilot()
 if stage=='smoke':
  result=m.train_model('HISTORICAL_WEATHER',seed,smoke=True,smoke_attempt=f'seed_{seed}_2k')
  run=OUT/'smoke'/f'seed_{seed}_2k'
 else:
  if seed>=9:
   from yc_rollout_recovery_20261101 import install
   install(m,OUT/'training/historical'/f'ppo_seed_{seed}')
  result=m.train_model('HISTORICAL_WEATHER',seed)
  run=OUT/'training/historical'/f'ppo_seed_{seed}'
 if result['run_status']!='completed':raise RuntimeError(result)
 cfg=json.loads((run/'training_config.json').read_text())
 expected=json.loads((ROOT/'2V02/results/yc_random_weather_ppo/004_03/training_verified/historical/ppo_seed_0/training_config.json').read_text())
 for field in ['effective_ppo','reward','action_grid','action_safety','normalization','schedule_seed']:
  if cfg[field]!=expected[field]:raise RuntimeError(f'contract mismatch {field}')
 episodes=pd.read_csv(run/'training_episode_summary.csv')
 if episodes.empty:raise RuntimeError('no completed episodes')
 for col in ['yield','fertilizer','irrigation','reward']:
  if col in episodes and not np.isfinite(pd.to_numeric(episodes[col],errors='coerce')).all():raise RuntimeError('nonfinite '+col)
 if stage=='smoke':
  write('smoke_gate.json',dict(passed=True,seed=seed,completed_episodes=len(episodes),steps=result['total_timesteps_actual'],contract_fields_match=True,criterion='execution, finite episode metrics, original training/reward/action contract; no performance selection'))
 else:
  m.evaluate_one(run/'models/checkpoint_100000.zip','HISTORICAL_WEATHER',seed,'observed_weather')
  write(f'seed_{seed}_completed.json',result)
def batch(resume_batch=False):
 if resume_batch:
  import psutil
  for proc in psutil.process_iter(['pid','cmdline']):
   args=proc.info.get('cmdline') or []
   if proc.info['pid']!=os.getpid() and any('run_yc_additional_seeds_8_15_20261101.py' in x for x in args) and any(x in args for x in ['batch','resume-batch']):raise RuntimeError('another batch process is active')
 if not resume_batch and (OUT/'batch_status.json').exists():raise FileExistsError('batch already registered; no automatic restart')
 write('batch_protocol.json',dict(seeds=list(range(8,16)),regime='HISTORICAL_WEATHER',total_timesteps_each=100000,checkpoint=100000,evaluation_years=list(range(2014,2024)),cpu_threads=1,memory_stop_mb=3000,retain_all_runs=True,replace_original_seeds=False,auto_tuning=False,stop_rules='execution error/resource stop/contract mismatch; never based on yield',source='2V02/results/yc_random_weather_ppo/004_03/run_controlled_pilot.py'))
 for seed in range(8,16):
  if resume_batch and (OUT/f'seed_{seed}_completed.json').exists():continue
  run=OUT/'training/historical'/f'ppo_seed_{seed}'
  stage='resume' if resume_batch and (run/'recovery/latest.txt').exists() else 'formal'
  if resume_batch and stage=='formal' and run.exists() and any(run.iterdir()):raise RuntimeError(f'seed {seed} has existing files without recovery package; refuse from-zero restart')
  write('batch_status.json',dict(status='running',stage='training',seed=seed,time=time.time()))
  with (OUT/(f'seed_{seed}_resume_{int(time.time())}.log' if resume_batch else f'seed_{seed}.log')).open('x',encoding='utf-8') as log:
   result=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--stage',stage,'--seed',str(seed)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
  if result.returncode:
   write('batch_status.json',dict(status='stopped_on_error',seed=seed,returncode=result.returncode));return
 write('batch_status.json',dict(status='completed',seeds=list(range(8,16)),time=time.time()))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['smoke','formal','batch','resume','resume-batch'],required=True);p.add_argument('--seed',type=int,default=8);a=p.parse_args()
 try:
  if a.stage in ('batch','resume-batch'):
   gate=json.loads((OUT/'smoke_gate.json').read_text());assert gate['passed'];batch(resume_batch=a.stage=='resume-batch')
  elif a.stage=='resume':
   from yc_rollout_recovery_20261101 import resume
   result=resume(pilot(),OUT/'training/historical'/f'ppo_seed_{a.seed}',a.seed);write(f'seed_{a.seed}_completed.json',result)
   manifest=OUT/'training/historical'/f'ppo_seed_{a.seed}'/'run_manifest.json'
   if manifest.exists():manifest.rename(manifest.with_name(f'run_manifest_before_resume_{int(time.time())}.json'))
   manifest.write_text(json.dumps(result,indent=2),encoding='utf-8')
  else:worker(a.stage,a.seed)
 except Exception:
  OUT.mkdir(parents=True,exist_ok=True);(OUT/f'failure_{a.stage}_{a.seed}.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
