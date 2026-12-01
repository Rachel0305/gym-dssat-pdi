import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
from datetime import date
import json,gc,time,traceback
import pandas as pd
from budget_shield_engine_20261129 import BudgetNative,Native,R
O=R/'results/budget_yield_shield_repair_20261129';O.mkdir(exist_ok=True)
S=R/'results/full_season_rolling_7_14_20261129'
CASES=[(2023,'2023-05-08'),(2023,'2023-07-31'),(2015,'2015-06-13'),(2015,'2015-08-08')]
def put(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2),encoding='utf-8');tmp.replace(p)
def wait_memory():
 while int(dict(x.split(':',1) for x in Path('/proc/meminfo').read_text().splitlines())['MemAvailable'].split()[0])<2097152:print('WAIT_MEMORY',flush=True);time.sleep(30)
def fullgate(v,b,budget):return v['status']=='ok' and v['irrigation']<=min(b['irrigation'],budget) and v['nitrogen']<=b['nitrogen'] and v['yield_kg_ha']>=b['yield_kg_ha']-1e-7
try:
 history=[]
 for y in [2004,2005,2006,2007,2008,2009,2010,2011,2013]:
  wait_memory();e=Native(O/'historical_budget'/str(y),y);v=e.rollout('original',e.actual_root,{},date(y,1,1));assert v['status']=='ok';history.append(dict(year=y,water=v['irrigation'],yield_kg_ha=v['yield_kg_ha']));print('HISTORY',history[-1],flush=True);del e;gc.collect()
 budget=int(pd.DataFrame(history).water.median()//15*15);put(O/'fixed_budget.json',dict(budget_mm=budget,method='historical median rounded down to 15mm',history=history,excluded=[2012],target_year_results_used=False))
 print('FROZEN BUDGET',budget,flush=True);rows=[]
 for i,(year,ds) in enumerate(CASES):
  wait_memory();root=S/str(year)/'perfect_7_14';daily=json.loads((root/'days'/f'{ds.replace("-","")}.json').read_text());state=daily['committed']['before'];past=json.loads((root/'branches/actual_verification/decisions.json').read_text());prefix={x['date']:x['applied'] for x in past if x['date']<ds};e=BudgetNative(O/'cases'/ds,year);today=date.fromisoformat(ds)
  put(O/'progress.json',dict(case=i+1,date=ds,stage='forecast_selection',budget=budget))
  if sum(v//4*15 for v in prefix.values())>budget:
   rows.append(dict(date=ds,status='historical_budget_infeasible',joint_pass=False,changed=False));pd.DataFrame(rows).to_csv(O/'case_results.csv',index=False);del e;continue
  by_h={};refs={}
  for h in [7,14]:
   w,wm=e.forecast(today,h,f'h{h}');ref=e.rollout_budget(f'h{h}_reference',w,prefix,today,budget,expected=state);assert ref['status']=='ok';refs[h]=ref;by_h[h]={}
   for dose in ref['first_step']['legal_doses']:
    v=ref if dose==ref['first_step']['applied']//4*15 else e.rollout_budget(f'h{h}_i{dose}',w,prefix,today,budget,first=dose,expected=state)
    assert v['status']=='ok';by_h[h][dose]=v
  eligible=[]
  for dose,v in by_h[7].items():
   b=refs[7];long=by_h[14][dose]
   if fullgate(v,b,budget) and fullgate(long,refs[14],budget) and v['stress7']<=b['stress7']+1e-8 and v['AW7']>=b['AW7']-1e-5 and v['biomass7']>=b['biomass7']-1e-8:eligible.append(dose)
  if not eligible:raise RuntimeError('No feasible same-state reference/candidate')
  base_dose=refs[14]['first_step']['applied']//4*15
  chosen=min(eligible,key=lambda dose:(by_h[14][dose]['irrigation'],-by_h[14][dose]['yield_kg_ha'],abs(dose-base_dose),dose))
  decision=dict(date=ds,budget=budget,eligible=eligible,selected_dose=chosen,reference_dose=base_dose,original_proposal=daily['committed']['proposal']//4*15,predictions={str(h):{str(d):{k:v[k] for k in ['yield_kg_ha','irrigation','stress7','AW7','biomass7']} for d,v in vals.items()} for h,vals in by_h.items()},information_boundary='decision frozen before actual outcomes')
  put(e.out/'decision.json',decision)
  # Only after decision is frozen, use whole actual weather to score.
  base=e.rollout_budget('actual_reference',e.actual_root,prefix,today,budget,first=base_dose,expected=state)
  actual=base if chosen==base_dose else e.rollout_budget('actual_selected',e.actual_root,prefix,today,budget,first=chosen,expected=state)
  assert base['status']==actual['status']=='ok';assert e.same(by_h[14][chosen]['first_step']['after'],actual['first_step']['after'])
  row=dict(date=ds,status='ok',budget=budget,reference_dose=base_dose,selected_dose=chosen,old_dose=daily['committed']['applied']//4*15,reference_yield=base['yield_kg_ha'],selected_yield=actual['yield_kg_ha'],yield_delta=actual['yield_kg_ha']-base['yield_kg_ha'],reference_water=base['irrigation'],selected_water=actual['irrigation'],water_delta=actual['irrigation']-base['irrigation'],joint_pass=fullgate(actual,base,budget),changed=chosen!=base_dose,strict_improvement=actual['yield_kg_ha']>base['yield_kg_ha']+1e-7 or actual['irrigation']<base['irrigation'])
  rows.append(row);pd.DataFrame(rows).to_csv(O/'case_results.csv',index=False);put(e.out/'technical_smoke.json',dict(status='PASS',same_initial_state=True,actual_first_step_matches_forecast=True,budget_enforced_on_all_steps=True));print('CASE COMPLETE',row,flush=True);del e;gc.collect()
 frame=pd.DataFrame(rows);passed=bool(frame.status.eq('ok').all() and frame.joint_pass.all() and frame.get('strict_improvement',pd.Series(False,index=frame.index)).fillna(False).any())
 put(O/'status.json',dict(status='complete',technical_gate='PASS',effect_gate='PASS' if passed else 'FAIL',expand=False,next_stage='full_season_validation_requires_separate_gate' if passed else 'STOP_AT_CASE_SMOKE',no_training=True,fixed_budget=budget))
 print('SMOKE COMPLETE',passed,flush=True)
except Exception:
 put(O/'failure.json',dict(error=traceback.format_exc()));raise
