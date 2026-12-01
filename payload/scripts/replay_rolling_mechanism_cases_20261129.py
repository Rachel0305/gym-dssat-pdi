"""Frozen four-case action attribution. Real weather is used ex post only."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
from datetime import date
import json,sys
import pandas as pd
from rolling_native_engine_20261129 import Native,R
S=R/'results/full_season_rolling_7_14_20261129'
O=R/'results/rolling_mechanism_diagnosis_20261129'
# Before outcomes: earliest upper-layer added irrigation and late short-layer added
# irrigation in each of the two prespecified diagnostic years (2015, 2023).
CASES=[(2023,'2023-05-08'),(2023,'2023-07-31'),(2015,'2015-06-13'),(2015,'2015-08-08')]
out=[]
for year,ds in CASES[:1] if '--smoke' in sys.argv else CASES:
 root=S/str(year)/'perfect_7_14';daily=json.loads((root/'days'/f'{ds.replace("-","")}.json').read_text());c=daily['committed']
 history=json.loads((root/'branches/actual_verification/decisions.json').read_text());prefix={r['date']:r['applied'] for r in history if r['date']<ds}
 E=Native(O/'counterfactuals'/str(year)/ds,year);results={}
 for label,dose in [('model_action',c['proposal']//4*15),('controller_action',c['applied']//4*15)]:
  r=E.rollout(label,E.actual_root,prefix,date.fromisoformat(ds),first=dose,expected=c['before'])
  assert r['status']=='ok' and E.same(r['first_step']['before'],c['before']) and r['first_step']['applied']==dose//15*4
  if label=='controller_action':assert E.same(r['first_step']['after'],c['after'])
  results[label]=r
  print('CASE',ds,label,r['yield_kg_ha'],r['irrigation'],flush=True)
 a,b=results['controller_action'],results['model_action']
 out.append(dict(year=year,date=ds,model_dose=c['proposal']//4*15,controller_dose=c['applied']//4*15,model_yield=b['yield_kg_ha'],controller_yield=a['yield_kg_ha'],yield_delta=a['yield_kg_ha']-b['yield_kg_ha'],model_water=b['irrigation'],controller_water=a['irrigation'],water_delta=a['irrigation']-b['irrigation'],score_delta=a['score']-b['score'],strict_joint_pass=a['yield_kg_ha']>=b['yield_kg_ha'] and a['irrigation']<=b['irrigation']))
 del E
pd.DataFrame(out).to_csv(O/('counterfactual_smoke.csv' if '--smoke' in sys.argv else 'counterfactual_results.csv'),index=False)
print('PASS: same prefix, same initial state, fixed original-DQN continuation; only current action differs.',flush=True)
