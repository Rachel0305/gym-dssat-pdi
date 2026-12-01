"""Serial isolated evaluation of completed HL106; no training entrypoint."""
from pathlib import Path
import os,sys,json,subprocess,hashlib,time,fcntl
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/lc_evaluation_114_20261024'
SOURCE=ROOT/'results/four_site_forecast_110_20261023/LC/seed0'
if len(sys.argv)==1:OUT.mkdir(exist_ok=False)
def dump(name,value):
 p=OUT/name;t=p.with_suffix('.109.tmp');t.write_text(json.dumps(value,indent=2));os.replace(t,p)
if len(sys.argv)>1:
 stage=sys.argv[1];assert stage.startswith(('eval_','baseline_'))
 os.environ.update(FORECAST097_SITE='LC',FORECAST097_SEED='0');os.environ.pop('FORECAST097_SMOKE',None)
 source=ROOT/'scripts/run_four_site_forecast_114.py';text=source.read_text()
 old="OUT=BATCH/SITE/('smoke_seed0' if SMOKE else f'seed{SEED}')"
 assert old in text;text=text.replace(old,'OUT=ROOT/"results/lc_evaluation_114_20261024"')
 # Failed first evaluation created only its temporary directory, before any model was loaded.
 text=text.replace('tmp.mkdir();tempfile.tempdir=str(tmp)','tmp.mkdir(exist_ok=True);tempfile.tempdir=str(tmp)')
 text=text.replace('from forecast_memory_pause_099 import MemoryPause','from forecast_memory_pause_108 import MemoryPause')
 text=text.replace("path=OUT/f'forecast_seed{SEED}_ckpt{step}.zip'","path=ROOT/'results/four_site_forecast_110_20261023/LC/seed0'/f'forecast_seed{SEED}_ckpt{step}.zip'")
 ns={'__file__':str(source),'__name__':'isolated_evaluation107'}
 exec(compile(text,str(source),'exec'),ns);ns['worker'](stage);sys.exit(0)
lock=(OUT/'evaluation107.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert json.loads((SOURCE/'training_finished.json').read_text())['actual_final_steps']==100080
protected=list(SOURCE.glob('forecast*.zip'))+[SOURCE/'training_steps.csv',SOURCE/'ppo_optimization_metrics.csv']
def hashes():return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
before=hashes();dump('evaluation107_protected_before.json',before)
completed=[];baselines=[]
try:
 for stage in [f'eval_{step}_{year}' for step in [25000,50000,75000,100000] for year in range(2014,2024)]+[f'baseline_{year}' for year in range(2014,2024)]:
  summary=OUT/f'{stage}_summary.json'
  if summary.exists():
   row=json.loads(summary.read_text())
   if stage.startswith('eval_'):completed.append(row)
   else:baselines.append(row)
   continue
  dump('manager_status.json',dict(status='evaluating' if stage.startswith('eval_') else 'baseline_replay',stage=stage,evaluations_completed=len(completed),baselines_completed=len(baselines),pid=os.getpid()))
  with (OUT/f'{stage}_114.log').open('x') as log:
   result=subprocess.run([sys.executable,str(Path(__file__).resolve()),stage],stdout=log,stderr=subprocess.STDOUT)
  assert result.returncode==0,(stage,result.returncode)
  row=json.loads(summary.read_text())
  if stage.startswith('eval_'):
   completed.append(row);dump('evaluation_summaries_partial.json',completed)
  else:
   baselines.append(row);dump('baseline_replays.json',baselines)
 assert before==hashes(),'Training artifacts changed'
 dump('evaluation107_protected_check.json',dict(unchanged=True))
 dump('evaluation_summaries.json',completed)
 dump('result.json',dict(status='completed_100k_and_40_evaluations',site='LC',seed=0,training_source=str(SOURCE.relative_to(ROOT)),evaluations=40,baseline_replays=10))
 dump('manager_status.json',dict(status='completed',evaluations_completed=40,baselines_completed=10))
except BaseException:
 import traceback
 dump('FAILED_evaluation107.json',dict(traceback=traceback.format_exc(),evaluations_completed=len(completed),baselines_completed=len(baselines)))
 raise
