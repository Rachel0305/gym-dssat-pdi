"""Isolated recovery verification and continuation; never overwrite 104 artifacts."""
from pathlib import Path
import os,sys,csv,json,hashlib,time,shutil
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'results/four_site_forecast_114_20261024/LC/seed4'
BUNDLE=SOURCE/'recovery_34272'
MODE=sys.argv[1]
assert MODE in ['qaA','qaB','formal']
OUT=ROOT/'results/lc_recovery_115_20261024'/MODE
if '--stage' in sys.argv:
 OUT=ROOT/'results/lc_recovery_115_20261024/formal'
 os.environ.update(FORECAST097_SITE='LC',FORECAST097_SEED='4',FORECAST097_SMOKE='0')
 runner=ROOT/'scripts/run_four_site_forecast_115.py';text=runner.read_text()
 text=text.replace("OUT=BATCH/SITE/('smoke_seed0' if SMOKE else f'seed{SEED}')",'OUT=Path('+repr(str(OUT))+')')
 ns={'__file__':str(runner),'__name__':'recovery115_evaluation'}
 exec(compile(text,str(runner),'exec'),ns);ns['worker'](sys.argv[-1]);sys.exit(0)
assert not OUT.exists(),'Never overwrite recovery attempt' 
OUT.mkdir(parents=True)
os.environ.update(FORECAST097_SITE='LC',FORECAST097_SEED='4')
os.environ.pop('FORECAST097_SMOKE',None)
# Copy only the durable prefix corresponding to the saved optimizer boundary.
for name,key in [('training_steps.csv','step'),('ppo_optimization_metrics.csv','timesteps')]:
 with (SOURCE/name).open() as f:
  reader=csv.DictReader(f);fields=reader.fieldnames;rows=[]
  for row in reader:
   try:step=int(row[key])
   except (ValueError,TypeError):break
   if step<=34272:rows.append(row)
 assert [int(r[key]) for r in rows]==list(range(1,34273)) if key=='step' else [int(r[key]) for r in rows]==list(range(144,34273,144))
 with (OUT/name).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
runner=ROOT/'scripts/run_four_site_forecast_115.py'
text=runner.read_text()
def change(old,new):
 global text
 assert old in text,old
 text=text.replace(old,new)
change("OUT=BATCH/SITE/('smoke_seed0' if SMOKE else f'seed{SEED}')",'OUT=Path('+repr(str(OUT))+')')
change("training_log=(OUT/'training_steps.csv').open('w',newline='')", "training_log=(OUT/'training_steps.csv').open('a',newline='')")
change("    training_writer.writerow(['step','year','yrdoy','action','legal_count','I','N','reward','terminated','truncated']+[f'obs_{k}' for k in range(BASE_DIM+12)])",'    # Existing durable CSV header retained.')
change('    counter=[0]','    counter=[34272]')
change("if self.model.num_timesteps>0 and self.model.num_timesteps%1008==0:","if self.model.num_timesteps>34272 and self.model.num_timesteps%1008==0:")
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
 assert model.num_timesteps==34272 and model._n_updates==1190
 return model
ns['restore_recovered']=restore
if MODE.startswith('qa'):
 ns['ACTUAL']=34416
if MODE=='formal':
 for name in ['forecast_seed4_ckpt25000.zip','checkpoint_25000_metadata.json']:
  shutil.copy2(SOURCE/name,OUT/name)
ns['worker']('train')
