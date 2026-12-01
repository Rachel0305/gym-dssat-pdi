"""Fill missing annual water productivity once, then aggregate complete seed metrics."""
from pathlib import Path
import sys,time,json,traceback,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from run_yc_additional_seeds_8_15_20261101 import OUT,pilot
import pandas as pd,numpy as np
STORE=OUT/'resource_metrics';STORE.mkdir(exist_ok=True)
sys.stdout=(OUT/'resource_metrics_collector.log').open('a',encoding='utf-8',buffering=1);sys.stderr=sys.stdout

def aggregate():
 frames=[pd.read_csv(p) for p in sorted(STORE.glob('seed_*.csv'))]
 if not frames:return
 d=pd.concat(frames,ignore_index=True);d.to_csv(STORE/'annual_metrics_all_completed.csv',index=False)
 d.groupby('seed').agg(years=('year','nunique'),grain_yield_kg_ha=('grain_yield_kg_ha','mean'),total_irrigation_mm=('total_irrigation_mm','mean'),total_n_kg_ha=('total_n_kg_ha','mean'),WP_ET_kg_m3=('WP_ET_kg_m3','mean'),PFP_N=('PFP_N','mean')).reset_index().to_csv(STORE/'seed_mean_metrics.csv',index=False)
try:
 while True:
  for seed in range(8,16):
   destination=STORE/f'seed_{seed}.csv'
   if destination.exists() or not (OUT/f'seed_{seed}_completed.json').exists():continue
   evaluation=OUT/'evaluation/observed_weather/historical'/f'ppo_seed_{seed}'
   direct=evaluation/'annual_resource_metrics.csv'
   if direct.exists():data=pd.read_csv(direct)
   elif seed==8:
    source=ROOT/'2V02/deliverables/YC/historical/seed_08/tables/five_scenario_season_summary.csv';q=pd.read_csv(source,keep_default_na=False);q=q[q.scenario=='rl_candidate']
    data=q[['year','grain_yield_kg_ha','actual_irrigation_mm','actual_nitrogen_kg_ha','etcp_mm','WP_ET_kg_m3']].rename(columns={'actual_irrigation_mm':'total_irrigation_mm','actual_nitrogen_kg_ha':'total_n_kg_ha','etcp_mm':'ETCP_mm'}).copy();data['PFP_N']=data.grain_yield_kg_ha/data.total_n_kg_ha.replace(0,np.nan);data['seed']=8
   else:
    print(f'[resource-replay] seed={seed} start',flush=True)
    m=pilot();m.TASK_ROOT=OUT/'resource_replays';m.EVAL_RUN_ROOT=OUT/'resource_replays';m.EVAL_ROOT=m.EVAL_RUN_ROOT
    target=m.EVAL_RUN_ROOT/'observed_weather/historical'/f'ppo_seed_{seed}'/'annual_resource_metrics.csv'
    if not target.exists():m.evaluate_one(OUT/'training/historical'/f'ppo_seed_{seed}'/'models/checkpoint_100000.zip','HISTORICAL_WEATHER',seed,'observed_weather')
    data=pd.read_csv(target)
   expected=pd.read_csv(evaluation/'evaluation_episode_level.csv').set_index('evaluation_weather_year');check=data.set_index('year').sort_index()
   assert len(data)==10 and set(data.year)==set(range(2014,2024))
   assert np.allclose(check.grain_yield_kg_ha,expected.sort_index()['yield'],atol=1e-5,rtol=0)
   data.to_csv(destination,index=False);aggregate();print(f'[resource-complete] seed={seed} WP_ET={data.WP_ET_kg_m3.mean():.4f}',flush=True)
  if len(list(STORE.glob('seed_[0-9]*.csv')))==8:
   (STORE/'collector_status.json').write_text(json.dumps({'status':'completed','seeds':list(range(8,16))},indent=2));break
  status=json.loads((OUT/'batch_status.json').read_text())
  if status['status'] not in ['running','completed']:
   (STORE/'collector_status.json').write_text(json.dumps({'status':'stopped_with_batch','batch':status},indent=2));break
  time.sleep(20)
except Exception:
 (STORE/'collector_failure.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
