"""Isolated recovery verification and continuation; never overwrite 104 artifacts."""
from pathlib import Path
import os,sys,csv,json,hashlib,time,shutil
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'results/four_site_forecast_104_20261023/HL/seed0'
BUNDLE=SOURCE/'recovery_26208'
MODE=sys.argv[1]
assert MODE in ['verify','formal']
OUT=ROOT/'results/hl_recovery_106_20261023'/MODE
if MODE=='formal':
 assert json.loads((OUT.parent/'verify/recovery_verification.json').read_text())['status']=='passed'
 healthy=None
 while True:
  try:
   telemetry=json.loads((ROOT/'results/four_site_forecast_104_20261023/host_memory.json').read_text())
   ready=0<=time.time()-telemetry['updated_unix']<30 and telemetry['available_bytes']>=2*1024**3
  except (OSError,ValueError,KeyError):ready=False
  if ready:
   if healthy is None:healthy=time.monotonic()
   if time.monotonic()-healthy>=60:break
  else:healthy=None
  time.sleep(2)
assert not OUT.exists(),'Never overwrite recovery attempt' 
OUT.mkdir(parents=True)
os.environ.update(FORECAST097_SITE='HL',FORECAST097_SEED='0')
os.environ.pop('FORECAST097_SMOKE',None)
# Copy only the durable prefix corresponding to the saved optimizer boundary.
for name,key in [('training_steps.csv','step'),('ppo_optimization_metrics.csv','timesteps')]:
 with (SOURCE/name).open() as f:
  reader=csv.DictReader(f);fields=reader.fieldnames;rows=[]
  for row in reader:
   try:step=int(row[key])
   except (ValueError,TypeError):break
   if step<=26208:rows.append(row)
 assert [int(r[key]) for r in rows]==list(range(1,26209)) if key=='step' else [int(r[key]) for r in rows]==list(range(144,26209,144))
 with (OUT/name).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
runner=ROOT/'scripts/run_four_site_forecast_104.py'
text=runner.read_text()
def change(old,new):
 global text
 assert old in text,old
 text=text.replace(old,new)
change("OUT=BATCH/SITE/('smoke_seed0' if SMOKE else f'seed{SEED}')",'OUT=Path('+repr(str(OUT))+')')
change("training_log=(OUT/'training_steps.csv').open('w',newline='')", "training_log=(OUT/'training_steps.csv').open('a',newline='')")
change("    training_writer.writerow(['step','year','yrdoy','action','legal_count','I','N','reward','terminated','truncated']+[f'obs_{k}' for k in range(BASE_DIM+12)])",'    # Existing durable CSV header retained.')
change('    counter=[0]','    counter=[26208]')
change("if self.model.num_timesteps>0 and self.model.num_timesteps%1008==0:","if self.model.num_timesteps>26208 and self.model.num_timesteps%1008==0:")
change("model=MaskablePPO('MlpPolicy',env,verbose=0,seed=SEED,device='cpu',**engine.base03222.base.ppo_kwargs(runtime))", "model=restore_recovered(env);counter[0]=model.num_timesteps")
change("model.set_optimization_log(OUT/'ppo_optimization_metrics.csv')", "model.optimization_log_path=str(OUT/'ppo_optimization_metrics.csv')")
change('model.learn(total_timesteps=REQUESTED,reset_num_timesteps=True,callback=SaveCallback())','model.learn(total_timesteps=ACTUAL-model.num_timesteps,reset_num_timesteps=False,callback=SaveCallback())')
# Use the tested state restoration, retaining the metric-logging subclass.
helper=(ROOT/'src/forecast_recovery_101.py').read_text().replace('from sb3_contrib import MaskablePPO','from ppo_optimization_logging_104 import LoggedMaskablePPO as MaskablePPO')
ns={'__file__':str(runner),'__name__':'isolated_recovery106'}
exec(compile(text,str(runner),'exec'),ns)
exec(compile(helper,'recovery106_helper','exec'),ns)
def restore(env):
 model=ns['restore_bundle'](BUNDLE,env)
 assert model.num_timesteps==26208 and model._n_updates==910
 return model
ns['restore_recovered']=restore
if MODE=='verify':
 ns['ACTUAL']=26352
if MODE=='formal':
 for name in ['forecast_seed0_ckpt25000.zip','checkpoint_25000_metadata.json']:
  shutil.copy2(SOURCE/name,OUT/name)
ns['worker']('train')
if MODE=='verify':
 # Exact comparison with the already recorded next rollout and optimization.
 def read(path):
  with path.open() as f:return list(csv.DictReader(f))
 expected=[r for r in read(SOURCE/'training_steps.csv') if 26208<int(r['step'])<=26352]
 actual=[r for r in read(OUT/'training_steps.csv') if 26208<int(r['step'])<=26352]
 assert len(actual)==144 and actual==expected,'Recovered trajectory differs'
 expected=[r for r in read(SOURCE/'ppo_optimization_metrics.csv') if int(r['timesteps'])==26352]
 actual=[r for r in read(OUT/'ppo_optimization_metrics.csv') if int(r['timesteps'])==26352]
 assert actual==expected and len(actual)==1,'Recovered PPO metrics differ'
 (OUT/'recovery_verification.json').write_text(json.dumps(dict(status='passed',restored_step=26208,final_step=26352,step_rows_exact=True,optimization_metrics_exact=True)))

if MODE=='formal':
 def read_rows(path):
  with path.open() as f:return list(csv.DictReader(f))
 steps=read_rows(OUT/'training_steps.csv');metrics=read_rows(OUT/'ppo_optimization_metrics.csv')
 assert [int(r['step']) for r in steps]==list(range(1,100081))
 assert [int(r['timesteps']) for r in metrics]==list(range(144,100081,144))
 ns['dump']('training_log_gate.json',dict(status='passed',rows=len(steps)))
 ns['dump']('optimization_log_gate.json',dict(status='passed',rows=len(metrics),last_step=100080))
 completed=[]
 for step in [25000,50000,75000,100000]:
  for year in range(2014,2024):
   stage=f'eval_{step}_{year}'
   ns['dump']('manager_status.json',dict(status='evaluating',stage=stage,evaluations_completed=len(completed)))
   ns['worker'](stage)
   completed.append(json.loads((OUT/f'{stage}_summary.json').read_text()))
   ns['dump']('evaluation_summaries_partial.json',completed)
 ns['dump']('evaluation_summaries.json',completed)
 baselines=[]
 for year in range(2014,2024):
  ns['worker'](f'baseline_{year}')
  baselines.append(json.loads((OUT/f'baseline_{year}_summary.json').read_text()))
 ns['dump']('baseline_replays.json',baselines)
 ns['dump']('result.json',dict(status='completed_100k_and_40_evaluations',site='HL',seed=0,recovered_from=26208,evaluations=40))
 ns['dump']('manager_status.json',dict(status='completed',evaluations_completed=40))
