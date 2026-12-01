"""One recovered seed, serial stage subprocesses; no automatic crash retry."""
from pathlib import Path
import os,sys,json,time,subprocess,hashlib,traceback,csv
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from forecast_thread_guard_115 import ThreadGuard
import psutil
BASE=ROOT/'results/lc_recovery_115_20261024';OUT=BASE/'formal'
SOURCE=ROOT/'results/four_site_forecast_114_20261024/LC/seed4'
assert json.loads((BASE/'recovery_verification.json').read_text())['status']=='passed'
assert not OUT.exists(),'Never overwrite recovery run'
def digest(paths):return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
original=list(SOURCE.glob('forecast*.zip'))+[SOURCE/'training_steps.csv',SOURCE/'ppo_optimization_metrics.csv']
before=digest(original)
(BASE/'original_protected_before.json').write_text(json.dumps(before,indent=2))
def dump(name,obj):
 p=OUT/name;tmp=p.with_suffix('.115.tmp');tmp.write_text(json.dumps(obj,indent=2));os.replace(tmp,p)
def run(args,stage):
 with (BASE/f'{stage}_manager.log').open('x') as log:
  child=subprocess.Popen([sys.executable,str(ROOT/'scripts/resume_lc_115.py'),*args],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  guard=ThreadGuard(OUT)
  while child.poll() is None:
   try:tree=[psutil.Process(child.pid),*psutil.Process(child.pid).children(recursive=True)]
   except psutil.Error:tree=[]
   if OUT.exists():
    try:guard.observe(tree)
    except psutil.Error:pass
    rss=0
    for q in tree:
     try:rss+=q.memory_info().rss
     except psutil.Error:pass
    dump('live_resource.json',dict(stage=stage,pid=child.pid,tree_rss_mib=rss/1024**2,updated_unix=time.time()))
   time.sleep(2)
  assert child.returncode==0,(stage,child.returncode)
try:
 run(['formal'],'train')
 with (OUT/'training_steps.csv').open() as f:steps=list(csv.DictReader(f))
 with (OUT/'ppo_optimization_metrics.csv').open() as f:metrics=list(csv.DictReader(f))
 assert [int(r['step']) for r in steps]==list(range(1,100081))
 assert [int(r['timesteps']) for r in metrics]==list(range(144,100081,144))
 dump('training_log_gate.json',dict(status='passed',rows=len(steps)))
 dump('optimization_log_gate.json',dict(status='passed',rows=len(metrics),last_step=100080))
 del steps,metrics
 newpaths=list(OUT.glob('forecast*.zip'))+[OUT/'training_steps.csv',OUT/'ppo_optimization_metrics.csv'];newbefore=digest(newpaths)
 completed=[];baselines=[]
 for stage in [f'eval_{step}_{year}' for step in [25000,50000,75000,100000] for year in range(2014,2024)]+[f'baseline_{year}' for year in range(2014,2024)]:
  dump('manager_status.json',dict(status='evaluating' if stage.startswith('eval_') else 'baseline_replay',stage=stage,evaluations_completed=len(completed),baselines_completed=len(baselines)))
  run(['formal','--stage',stage],stage)
  row=json.loads((OUT/f'{stage}_summary.json').read_text())
  assert json.loads((OUT/f'{stage}_resource_closure.json').read_text())['status']=='passed'
  if stage.startswith('eval_'):completed.append(row);dump('evaluation_summaries_partial.json',completed)
  else:baselines.append(row);dump('baseline_replays.json',baselines)
 assert before==digest(original) and newbefore==digest(newpaths)
 dump('protected_files_check.json',dict(unchanged=True,original_training_unchanged=True,new_training_unchanged_by_evaluation=True))
 dump('evaluation_summaries.json',completed)
 dump('result.json',dict(status='completed_100k_and_40_evaluations',site='LC',seed=4,recovered_from=34272,evaluations=40,baseline_replays=10))
 dump('manager_status.json',dict(status='completed',evaluations_completed=40,baselines_completed=10))
except BaseException:
 (BASE/'FAILED_manager.json').write_text(json.dumps(dict(traceback=traceback.format_exc()),indent=2));raise
