from pathlib import Path
import json,shutil
import pandas as pd
R=Path(__file__).resolve().parents[1];B=R/'results/all_models_best_checkpoint_three_sets_20261129';q=pd.read_csv(B/'four_stage_candidates.csv',keep_default_na=False)
lookup={str(r.model).replace('\\','/'):(r.policy_id,r) for r in q.itertuples()};records=[]
roots=[R/'results/top8_all_four_three_sets_20261128/replays',R/'results/top8_dqn_r3_three_sets_20261127/replays']
for root in roots:
 for p in root.glob('*/*/*/seasons.csv'):
  data=pd.read_csv(p)
  for x in data.to_dict('records'):
   model=str(x['model']).replace('\\','/');match=lookup.get(model)
   if not match:continue
   pid,r=match;year=int(x['year'])
   if r.site=='FQ' and year==2018:continue
   source=p.parent/str(year)/'daily.csv';dest=B/'replays'/pid/str(year)
   if (dest/'season.json').exists() or not source.exists():continue
   daily=pd.read_csv(source,usecols=['irrigation_executed_mm','nitrogen_executed_kg_ha'])
   assert abs(daily.irrigation_executed_mm.sum()-x['irrigation_mm'])<.01
   assert abs(daily.nitrogen_executed_kg_ha.sum()-x['nitrogen_kg_ha'])<.01
   assert abs(x['WP_ET_kg_m3']-x['yield_kg_ha']/(10*x['ETCP_mm']))<1e-8
   dest.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest/'daily.csv')
   x.update(policy_id=pid,regime=r.regime,stage=r.stage,cache_source=str(p.relative_to(R)))
   (dest/'season.json').write_text(json.dumps(x,indent=2),encoding='utf-8');records.append(dict(policy_id=pid,year=year,source=str(source.relative_to(R))))
pd.DataFrame(records).to_csv(B/'reused_season_manifest.csv',index=False);print('REUSED',len(records))
