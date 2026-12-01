"""YC historical seed8: ten deterministic snapshots, archived four-baseline comparison."""
from pathlib import Path
import sys,importlib.util,shutil,json,hashlib
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'src/055_yca_lowIC_site_transfer'))
from run_yc_additional_seeds_8_15_20261101 import pilot,OUT as BATCH
import run_055_03_yca_lowIC_five_scenario_figures as plot
from sb3_contrib import MaskablePPO
import torch
torch.set_num_threads(1)
OUT=ROOT/'2V02/deliverables/YC/historical/seed_08';OUT.mkdir(exist_ok=False)
for name in ['figures','tables','snapshots']: (OUT/name).mkdir()
model_path=BATCH/'training/historical/ppo_seed_8/models/checkpoint_100000.zip'
expected=pd.read_csv(BATCH/'evaluation/observed_weather/historical/ppo_seed_8/evaluation_episode_level.csv').set_index('evaluation_weather_year')
base=ROOT/'benchmark_results/055_03_yca_lowIC_055_00_yca_lowIC_expanded_action_maskableppo_auto_nstd050_minimal_five_scenario_figures_ckpt100000/tables'
scenarios=['null','recorded_farmer_template','dssat_auto_external_n','official_extension_expert']
bd=pd.read_csv(base/'055_03_yca_five_scenario_daily.csv',keep_default_na=False);bs=pd.read_csv(base/'055_03_yca_five_scenario_season_summary.csv',keep_default_na=False)
bs=bs[bs.scenario.isin(scenarios)].copy();bd=bd[bd.scenario.isin(scenarios)].copy()
assert len(bs)==40
m=pilot();m.TASK_ROOT=OUT;m.EVAL_ROOT=OUT;m.EVAL_RUN_ROOT=OUT
config,ec=m.make_run_config('HISTORICAL_WEATHER',8,OUT)
schedule=[{'episode_index':i+1,'historical_year':year,'weather_seed':''} for i,year in enumerate(range(2014,2024))]
env=m.ScheduledEpisodeEnv(config,ec,schedule,'HISTORICAL_WEATHER',8,'seed8_five_scenario',m.EVAL_RUNTIME_SEED)
model=MaskablePPO.load(str(model_path),device='cpu');frames=[];summary=[];closure=[]
try:
 for year in range(2014,2024):
  obs,_=env._gym_env.reset();done=False;steps=0
  while not done and steps<260:
   action,_=model.predict(obs,deterministic=True,action_masks=env._gym_env.action_masks());obs,reward,term,trunc,info=env._gym_env.step(action);done=bool(term or trunc);steps+=1
  if not done:raise RuntimeError(f'incomplete year {year}')
  target=OUT/'snapshots'/str(year);shutil.copytree(plot.snapshot_from_env(env.current_env),target)
  daily=plot.daily_from_snapshot(target,year,'rl_candidate');last=daily.iloc[-1];metrics=plot.baseline.metrics_from_snapshot(target,float(last.grain_yield_kg_ha))
  replay_yield=float(env.episode_rows[-1]['yield']);expected_yield=float(expected.loc[year,'yield']);assert abs(replay_yield-expected_yield)<1e-5,(year,replay_yield,expected_yield)
  for col,k in [('irrigation','actual_irrigation_mm'),('fertilizer','actual_nitrogen_kg_ha')]:assert abs(float(expected.loc[year,col])-metrics[k])<1e-5
  frames.append(daily)
  closure.append(dict(year=year,expected_yield=expected_yield,replay_yield=replay_yield,snapshot_yield=float(last.grain_yield_kg_ha),difference=replay_yield-expected_yield))
  summary.append(dict(station_code='YCA',site='YC',year=year,scenario='rl_candidate',grain_yield_kg_ha=replay_yield,actual_irrigation_mm=metrics['actual_irrigation_mm'],actual_nitrogen_kg_ha=metrics['actual_nitrogen_kg_ha'],etcp_mm=metrics['etcp_mm'],WP_ET_kg_m3=metrics['WP_ET_kg_m3'],PFP_N_kg_kg=metrics['PFP_N_kg_kg'],snapshot_path=str(target.relative_to(ROOT))))
  print(f'[seed8 replay] {year} yield={replay_yield:.2f}',flush=True)
finally:env.close()
combined=plot.add_unified_reward(pd.concat([bd,*frames],ignore_index=True))
all_summary=pd.concat([bs,pd.DataFrame(summary)],ignore_index=True)
for col in ['grain_yield_kg_ha','actual_irrigation_mm','actual_nitrogen_kg_ha','WP_ET_kg_m3','PFP_N_kg_kg','etcp_mm']:all_summary[col]=pd.to_numeric(all_summary[col],errors='coerce')
combined.to_csv(OUT/'tables/five_scenario_daily.csv',index=False);all_summary.to_csv(OUT/'tables/five_scenario_season_summary.csv',index=False)
events=combined[(combined.irrigation_executed_mm>0)|(combined.nitrogen_executed_kg_ha>0)];events.to_csv(OUT/'tables/five_scenario_management_events.csv',index=False)
pd.DataFrame(closure).to_csv(OUT/'tables/replay_closure.csv',index=False)
plot.LABELS['rl_candidate']='Historical PPO seed 8'
for year in range(2014,2024):
 old=plot.plot_year(combined[combined.year==year],year,OUT/'figures');old.rename(old.with_name(f'YC_seed08_{year}_five_scenario_daily.png'))
plot.draw_grouped(all_summary,list(range(2014,2024)),plot.METRIC_COLUMNS,OUT/'figures/YC_seed08_five_scenario_metrics.png')
plot.draw_grouped(all_summary,list(range(2014,2024)),plot.RESOURCE_COLUMNS,OUT/'figures/YC_seed08_five_scenario_management.png')
metrics=['grain_yield_kg_ha','actual_irrigation_mm','actual_nitrogen_kg_ha','WP_ET_kg_m3','PFP_N_kg_kg']
means=all_summary.groupby('scenario')[metrics].mean();means.to_csv(OUT/'tables/ten_year_means.csv')
gaps=[]
for b in scenarios:
 for metric in metrics:
  v=means.loc['rl_candidate',metric];bv=means.loc[b,metric]
  q=all_summary[all_summary.scenario=='rl_candidate'].set_index('year')[metric];z=all_summary[all_summary.scenario==b].set_index('year')[metric];delta=q-z
  gaps.append(dict(baseline=b,metric=metric,ppo_mean=v,baseline_mean=bv,difference=v-bv,years_ppo_higher=int((delta>1e-6).sum()),years_defined=int(delta.notna().sum())))
pd.DataFrame(gaps).to_csv(OUT/'tables/gaps_vs_four_baselines.csv',index=False)
# Explicitly audit events for the candidate; retain full event table and year-specific evidence.
aud=[]
for year,q in events[events.scenario=='rl_candidate'].groupby('year'):
 I=q[q.irrigation_executed_mm>0];N=q[q.nitrogen_executed_kg_ha>0]
 aud.append(dict(year=int(year),irrigation_dap=I.dap.tolist(),irrigation_doses=I.irrigation_executed_mm.tolist(),nitrogen_dap=N.dap.tolist(),nitrogen_doses=N.nitrogen_executed_kg_ha.tolist(),minimum_i_gap=I.dap.sort_values().diff().min(),minimum_n_gap=N.dap.sort_values().diff().min()))
pd.DataFrame(aud).to_csv(OUT/'tables/management_timing_audit.csv',index=False)
(OUT/'provenance.json').write_text(json.dumps(dict(model=str(model_path.relative_to(ROOT)),sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),checkpoint=100000,seed=8,baseline_source=str(base.relative_to(ROOT)),new_training=False,new_model_replays=10,new_baseline_simulations=0,endpoint_closure=True),indent=2),encoding='utf-8')
print(means.to_string());print('OUTPUT',OUT)
