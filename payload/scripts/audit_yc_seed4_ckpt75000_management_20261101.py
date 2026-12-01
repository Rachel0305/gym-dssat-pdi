"""Audit event frequency and small-irrigation share for YC seed4 75K checkpoint."""
from pathlib import Path
import sys,json
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT/'src/055_yca_lowIC_site_transfer')]
from run_yc_additional_seeds_8_15_20261101 import pilot
from sb3_contrib import MaskablePPO
import torch
torch.set_num_threads(1)
OUT=ROOT/'results/yc_seed4_ckpt75000_management_audit_20261101'; OUT.mkdir(exist_ok=False)
BATCH=ROOT/'results/yc_random_weather_ppo/004_05/training/historical/ppo_seed_4/models/checkpoint_75000.zip'
assert BATCH.is_file()
m=pilot(); m.TASK_ROOT=OUT; m.EVAL_ROOT=OUT; m.EVAL_RUN_ROOT=OUT
cfg,ec=m.make_run_config('HISTORICAL_WEATHER',4,OUT)
schedule=[{'episode_index':i+1,'historical_year':year,'weather_seed':''} for i,year in enumerate(range(2014,2024))]
env=m.ScheduledEpisodeEnv(cfg,ec,schedule,'HISTORICAL_WEATHER',4,'seed4_ckpt75000_audit',m.EVAL_RUNTIME_SEED)
model=MaskablePPO.load(str(BATCH),device='cpu'); events=[]; annual=[]
old_step=m.ScheduledEpisodeEnv._step
def capture(self,action):
 result=old_step(self,action)
 info=dict(getattr(self.current_env,'last_action_info',{}) or {})
 i=float(info.get('safe_action_amir',0) or 0); n=float(info.get('safe_action_anfer',0) or 0)
 if i>0 or n>0:
  obs=dict(getattr(self.current_env,'last_obs_dict',{}) or {})
  events.append({'year':int((self.current_schedule or {}).get('historical_year',0)),'dap':obs.get('dap',np.nan),'action_index':int(np.asarray(action).item()),'irrigation_mm':i,'nitrogen_kg_ha':n})
 if result[2] or result[3]:
  r=env.episode_rows[-1];annual.append({'year':r['historical_year'],'yield_kg_ha':r['yield'],'irrigation_mm':r['irrigation'],'nitrogen_kg_ha':r['fertilizer']})
 return result
m.ScheduledEpisodeEnv._step=capture
try:
 for year in range(2014,2024):
  obs,_=env._gym_env.reset(); done=False; steps=0
  while not done and steps<260:
   action,_=model.predict(obs,deterministic=True,action_masks=env._gym_env.action_masks())
   obs,rew,term,trunc,info=env._gym_env.step(action); done=bool(term or trunc); steps+=1
  assert done,year
finally:
 m.ScheduledEpisodeEnv._step=old_step; env.close()
pd.DataFrame(events).to_csv(OUT/'management_events.csv',index=False);pd.DataFrame(annual).to_csv(OUT/'annual_closure.csv',index=False)
d=pd.DataFrame(events); I=d[d.irrigation_mm>0]; N=d[d.nitrogen_kg_ha>0]
baselines=pd.read_csv(ROOT/'results/advisor_evidence_065_20261018_attempt02/expert_event_counts_current.csv')
print(baselines[baselines.site.eq('YC')].to_string(index=False))
summary={'years':len(annual),'mean_yield':float(pd.DataFrame(annual).yield_kg_ha.mean()),'mean_irrigation':float(pd.DataFrame(annual).irrigation_mm.mean()),'mean_n':float(pd.DataFrame(annual).nitrogen_kg_ha.mean()),'irrigation_events_per_year':len(I)/10,'nitrogen_events_per_year':len(N)/10,'small_15mm_fraction':float((I.irrigation_mm<=15).mean()) if len(I) else None,'irrigation_doses':I.irrigation_mm.value_counts().to_dict(),'nitrogen_doses':N.nitrogen_kg_ha.value_counts().to_dict()}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))
