"""Evaluate original YC historical seeds 0-7 intermediate checkpoints, unchanged protocol."""
from pathlib import Path
import sys,json,traceback
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'scripts'))
from run_yc_additional_seeds_8_15_20261101 import pilot
OUT=ROOT/'results/yc_original_seed0_7_intermediate_evaluation_20261101'; OUT.mkdir(exist_ok=True)
summary=OUT/'checkpoint_mean_metrics.csv'; rows=[]
if summary.exists(): rows=pd.read_csv(summary).to_dict('records')
done={(int(r['seed']),int(r['checkpoint'])) for r in rows if r.get('status')=='complete'}
roots={0:ROOT/'results/yc_random_weather_ppo/004_03/training_verified/historical',1:ROOT/'results/yc_random_weather_ppo/004_03/training_verified/historical',2:ROOT/'results/yc_random_weather_ppo/004_03/training_verified/historical',3:ROOT/'results/yc_random_weather_ppo/004_05/training/historical',4:ROOT/'results/yc_random_weather_ppo/004_05/training/historical',5:ROOT/'results/yc_random_weather_ppo/004_05/training/historical',6:ROOT/'results/yc_random_weather_ppo/004_05/training/historical',7:ROOT/'results/yc_random_weather_ppo/004_05/training/historical'}
for seed in range(8):
 for checkpoint in (25000,50000,75000):
  if (seed,checkpoint) in done: continue
  model=roots[seed]/f'ppo_seed_{seed}'/'models'/f'checkpoint_{checkpoint}.zip'
  if not model.exists(): rows.append(dict(seed=seed,checkpoint=checkpoint,status='missing')); pd.DataFrame(rows).to_csv(summary,index=False); continue
  run=OUT/f'seed_{seed}_ckpt_{checkpoint}_capture_v2'; m=pilot(); m.TASK_ROOT=run; m.EVAL_ROOT=run; m.EVAL_RUN_ROOT=run/'evaluation'; m.EVAL_RUN_ROOT.mkdir(parents=True,exist_ok=True)
  try:
   m.evaluate_one(model,'HISTORICAL_WEATHER',seed,'observed_weather')
   ev=m.EVAL_RUN_ROOT/'observed_weather/historical'/f'ppo_seed_{seed}'/'evaluation_episode_level.csv'
   d=pd.read_csv(ev); assert len(d)==10 and d.evaluation_weather_year.nunique()==10
   metrics_path=m.EVAL_RUN_ROOT/'observed_weather/historical'/f'ppo_seed_{seed}'/'annual_resource_metrics.csv'
   q=pd.read_csv(metrics_path)
   assert len(q)==10 and q.year.nunique()==10
   rows.append(dict(seed=seed,checkpoint=checkpoint,status='complete',years=10,grain_yield_kg_ha=q.grain_yield_kg_ha.mean(),total_irrigation_mm=q.total_irrigation_mm.mean(),total_n_kg_ha=q.total_n_kg_ha.mean(),WP_ET_kg_m3=q.WP_ET_kg_m3.mean(),PFP_N=q.PFP_N.mean()))
   pd.DataFrame(rows).to_csv(summary,index=False); print(f'[complete] seed={seed} checkpoint={checkpoint}',flush=True)
  except Exception:
   rows.append(dict(seed=seed,checkpoint=checkpoint,status='error',error=traceback.format_exc())); pd.DataFrame(rows).to_csv(summary,index=False); raise
pd.DataFrame(rows).to_csv(summary,index=False); (OUT/'status.json').write_text(json.dumps({'status':'completed','completed':sum(r.get('status')=='complete' for r in rows)},indent=2))
