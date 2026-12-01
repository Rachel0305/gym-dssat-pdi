"""Capture annual ETCP/WP_ET during normal evaluation; no extra replay for future workers."""
from pathlib import Path
import shutil,json
import numpy as np,pandas as pd

def install(m):
 original_eval=m.evaluate_one
 def evaluate(model_path,regime,seed,eval_type):
  if eval_type!='observed_weather':return original_eval(model_path,regime,seed,eval_type)
  from run_055_03_yca_lowIC_five_scenario_figures import snapshot_from_env,baseline
  target=m.EVAL_RUN_ROOT/eval_type/('historical' if regime=='HISTORICAL_WEATHER' else 'random_weather')/f'ppo_seed_{seed}'
  old_step=m.ScheduledEpisodeEnv._step;captured=[]
  def step(env,action):
   result=old_step(env,action)
   if result[2] or result[3]:
    row=env.episode_rows[-1];year=int(row['historical_year']);source=snapshot_from_env(env.current_env)
    metrics=baseline.metrics_from_snapshot(source,float(row['yield']))
    save=target/'resource_summaries'/str(year);save.mkdir(parents=True,exist_ok=False);shutil.copy2(source/'Summary.OUT',save/'Summary.OUT')
    captured.append(dict(year=year,seed=int(seed),grain_yield_kg_ha=float(row['yield']),total_irrigation_mm=float(row['irrigation']),total_n_kg_ha=float(row['fertilizer']),ETCP_mm=metrics['etcp_mm'],WP_ET_kg_m3=metrics['WP_ET_kg_m3'],WP_ET_recomputed_kg_m3=float(row['yield'])/(10*metrics['etcp_mm']),PFP_N=float(row['yield'])/float(row['fertilizer']) if float(row['fertilizer'])>0 else np.nan,summary_path=str(save/'Summary.OUT')))
   return result
  m.ScheduledEpisodeEnv._step=step
  try:result=original_eval(model_path,regime,seed,eval_type)
  finally:m.ScheduledEpisodeEnv._step=old_step
  data=pd.DataFrame(captured).sort_values('year');assert len(data)==10 and data.year.nunique()==10
  data.to_csv(target/'annual_resource_metrics.csv',index=False)
  return result
 m.evaluate_one=evaluate
