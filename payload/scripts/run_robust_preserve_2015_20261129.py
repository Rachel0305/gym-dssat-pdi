"""Frozen attribution and three-tail weather smoke. Never auto-expands on failure."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
from datetime import date,timedelta
import json,sys,gc,time,hashlib,shutil,traceback
import pandas as pd
from budget_shield_engine_20261129 import Native,BudgetNative,R
from forecast_rain import read_wth_rows
O=R/'results/robust_preserve_2015_20261129';O.mkdir(exist_ok=True)
S=R/'results/full_season_rolling_7_14_20261129'
class Log:
 def __init__(self):self.term=sys.stdout;self.file=(O/'run.log').open('a',encoding='utf-8')
 def write(self,s):self.term.write(s);self.file.write(s);self.file.flush()
 def flush(self):self.term.flush();self.file.flush()
sys.stdout=Log()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def put(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2),encoding='utf-8');t.replace(p)
def wait_memory():
 while int(dict(x.split(':',1) for x in Path('/proc/meminfo').read_text().splitlines())['MemAvailable'].split()[0])<2097152:print('WAIT_MEMORY',flush=True);time.sleep(30)
def make_weather(e,today,h,tail):
 cut=today+timedelta(days=h-1);root=e.out/'weather'/f'h{h}_tail{tail}';dest=root/'HL';dest.mkdir(parents=True,exist_ok=True)
 for p in e.src.iterdir():
  if p.is_file() and p.suffix.lower()!='.wth' and not (dest/p.name).exists():shutil.copy2(p,dest/p.name)
 lines=[]
 for line in (e.src/f'CNHL{e.year%100:02d}01.WTH').read_text(encoding='utf-8-sig').splitlines():
  t=line.split()
  if len(t)>=5 and len(t[0])==7 and t[0].isdigit():
   day=date(e.year,1,1)+timedelta(days=int(t[0][-3:])-1)
   if day>cut:
    w=e.history[tail][date(tail,day.month,day.day)];line=f'{t[0]} {w["srad"]:5.1f} {w["tmax"]:5.1f} {w["tmin"]:5.1f} {w["rain"]:5.1f}'
  lines.append(line)
 target=dest/f'CNHL{e.year%100:02d}01.WTH';payload='\n'.join(lines)+'\n'
 if target.exists():assert target.read_text(encoding='utf-8')==payload
 else:target.write_text(payload,encoding='utf-8')
 checked=read_wth_rows([target]);assert all(checked[d]==e.actual[d] for d in e.actual if d<=cut);assert all(checked[d]==e.history[tail][date(tail,d.month,d.day)] for d in e.actual if d>cut)
 put(root/'provenance.json',dict(today=str(today),known_through=str(cut),horizon=h,tail=tail,path=str(target.relative_to(R)),sha256=hashlib.sha256(target.read_bytes()).hexdigest(),window_exact=True,outside_window_historical=True))
 return root
def gate(v,b,budget):return v['status']=='ok' and v['irrigation']<=min(b['irrigation'],budget) and v['yield_kg_ha']>=b['yield_kg_ha']-1e-7 and v['nitrogen']<=b['nitrogen']
try:
 wait_memory();e=Native(O/'factorial',2015)
 orig=read(S/'2015/controls/branches/original/decisions.json');old=read(S/'2015/perfect_7_14/branches/actual_verification/decisions.json');a={x['date']:x['applied'] for x in orig};b={x['date']:x['applied'] for x in old}
 diffs={d for d in set(a)|set(b) if a.get(d,0)!=b.get(d,0)};assert diffs=={'2015-06-13','2015-06-20','2015-08-08','2015-08-14'}
 combinations={};factorial=[]
 for june,aug in [(0,0),(1,0),(0,1),(1,1)]:
  prefix={str(date(2015,1,1)+timedelta(days=i)):a.get(str(date(2015,1,1)+timedelta(days=i)),0) for i in range(365)}
  if june:prefix.update({'2015-06-13':12,'2015-06-20':0})
  if aug:prefix.update({'2015-08-08':4,'2015-08-14':0})
  v=e.rollout(f'j{june}_a{aug}',e.actual_root,prefix,date(2016,1,1));assert v['status']=='ok' and v['irrigation']==105
  row=dict(june_advance=june,august_advance=aug,yield_kg_ha=v['yield_kg_ha'],irrigation=v['irrigation'],ETCP=v['ETCP'],WP_ET=v['WP_ET'],score=v['score']);factorial.append(row);combinations[(june,aug)]=v['yield_kg_ha'];print('FACTORIAL',row,flush=True)
 assert abs(combinations[0,0]-read(S/'2015/controls/branches/original/result.json')['yield_kg_ha'])<1e-5
 assert abs(combinations[1,1]-read(S/'2015/perfect_7_14/branches/actual_verification/result.json')['yield_kg_ha'])<1e-5
 pd.DataFrame(factorial).to_csv(O/'factorial_2015.csv',index=False)
 effects=dict(june_effect_without_august=combinations[1,0]-combinations[0,0],august_effect_without_june=combinations[0,1]-combinations[0,0],august_effect_with_june=combinations[1,1]-combinations[1,0],interaction=combinations[1,1]-combinations[1,0]-combinations[0,1]+combinations[0,0],combined_effect=combinations[1,1]-combinations[0,0])
 put(O/'factorial_effects.json',effects);print('EFFECTS',effects,flush=True)
 hist=[]
 for y,w in e.history.items():hist.append(dict(year=y,rain_may_oct=sum(v['rain'] for d,v in w.items() if 5<=d.month<=10)))
 hist.sort(key=lambda x:(x['rain_may_oct'],x['year']));tails=[hist[0]['year'],hist[len(hist)//2]['year'],hist[-1]['year']];assert len(set(tails))==3
 put(O/'frozen_scenarios.json',dict(method='historical May-Oct rain min/median/max',ranked_history=hist,selected=tails,case_outcomes_used=False));print('FROZEN TAILS',tails,flush=True)
 del e;gc.collect()
 budget=read(R/'results/budget_yield_shield_repair_20261129/fixed_budget.json')['budget_mm'];assert budget==120
 cases=[(2023,'2023-05-08'),(2023,'2023-07-31'),(2015,'2015-06-13'),(2015,'2015-08-08')];rows=[];predrows=[]
 for year,ds in cases:
  wait_memory();put(O/'progress.json',dict(stage='robust_case',date=ds));root=S/str(year)/'perfect_7_14';daily=read(root/'days'/f'{ds.replace("-","")}.json');current=daily['committed'];past=read(root/'branches/actual_verification/decisions.json');prefix={x['date']:x['applied'] for x in past if x['date']<ds};spent=sum(v//4*15 for v in prefix.values())
  if spent>budget:
   row=dict(date=ds,status='not_applicable_old_history_over_budget',spent=spent,budget=budget);rows.append(row);put(O/'cases'/ds/'not_applicable.json',row);pd.DataFrame(rows).to_csv(O/'robust_case_results.csv',index=False);print('NOT_APPLICABLE',row,flush=True);continue
  e=BudgetNative(O/'cases'/ds,year);by_s={};refs={};today=date.fromisoformat(ds)
  for h in [7,14]:
   for tail in tails:
    w=make_weather(e,today,h,tail);name=f'h{h}_y{tail}';ref=e.rollout_budget(name+'_reference',w,prefix,today,budget,expected=current['before']);assert ref['status']=='ok';refs[h,tail]=ref;options={}
    for dose in ref['first_step']['legal_doses']:
     v=ref if dose==ref['first_step']['applied']//4*15 else e.rollout_budget(name+f'_i{dose}',w,prefix,today,budget,first=dose,expected=current['before']);assert v['status']=='ok';options[dose]=v
     local=gate(v,ref,budget) and (h!=7 or (v['stress7']<=ref['stress7']+1e-8 and v['AW7']>=ref['AW7']-1e-5 and v['biomass7']>=ref['biomass7']-1e-8))
     predrows.append(dict(date=ds,horizon=h,tail=tail,dose=dose,reference_dose=ref['first_step']['applied']//4*15,yield_kg_ha=v['yield_kg_ha'],reference_yield=ref['yield_kg_ha'],yield_delta=v['yield_kg_ha']-ref['yield_kg_ha'],water=v['irrigation'],reference_water=ref['irrigation'],pass_gate=local))
    by_s[h,tail]=options;print('SCENARIO COMPLETE',ds,h,tail,flush=True)
  p=pd.DataFrame([x for x in predrows if x['date']==ds]);eligible=[dose for dose,g in p.groupby('dose') if len(g)==6 and g.pass_gate.all()]
  assert eligible;refd=next(iter(refs.values()))['first_step']['applied']//4*15;assert all(v['first_step']['applied']//4*15==refd for v in refs.values())
  chosen=min(eligible,key=lambda dose:(-float(p[p.dose==dose].yield_delta.min()),float(p[p.dose==dose].water.mean()),abs(dose-refd),dose))
  put(e.out/'decision.json',dict(date=ds,eligible=eligible,selected_dose=chosen,reference_dose=refd,budget=budget,tails=tails,selection='max worst paired yield gain; min mean water; closest reference',decision_frozen_before_actual_scoring=True))
  base=e.rollout_budget('actual_reference',e.actual_root,prefix,today,budget,first=refd,expected=current['before']);actual=base if chosen==refd else e.rollout_budget('actual_selected',e.actual_root,prefix,today,budget,first=chosen,expected=current['before']);assert base['status']==actual['status']=='ok'
  assert all(e.same(v[chosen]['first_step']['after'],actual['first_step']['after']) for v in by_s.values())
  row=dict(date=ds,status='ok',spent=spent,budget=budget,selected_dose=chosen,reference_dose=refd,old_dose=current['applied']//4*15,selected_yield=actual['yield_kg_ha'],reference_yield=base['yield_kg_ha'],yield_delta=actual['yield_kg_ha']-base['yield_kg_ha'],selected_water=actual['irrigation'],reference_water=base['irrigation'],water_delta=actual['irrigation']-base['irrigation'],joint_pass=gate(actual,base,budget),strict_gain=gate(actual,base,budget) and (actual['yield_kg_ha']>base['yield_kg_ha']+1e-7 or actual['irrigation']<base['irrigation']))
  rows.append(row);pd.DataFrame(rows).to_csv(O/'robust_case_results.csv',index=False);pd.DataFrame(predrows).to_csv(O/'scenario_predictions.csv',index=False);print('CASE COMPLETE',row,flush=True);del e;gc.collect()
 d=pd.DataFrame(rows);valid=d[d.status=='ok'];preserved=not(effects['june_effect_without_august']>0) or int(valid[valid.date=='2015-06-13'].iloc[0].selected_dose)==45
 effect=bool(len(valid)==3 and valid.joint_pass.all() and valid.strict_gain.any() and preserved)
 put(O/'status.json',dict(status='complete',technical_gate='PASS',case_gate='PASS' if effect else 'FAIL',beneficial_june_step_preserved=preserved,valid_cases=len(valid),budget_inapplicable_cases=1,full_season_started=False,expand=False,next_stage='STOP_AT_CASE_GATE' if not effect else 'REVIEW_PLAN_CONTINUATION_BEFORE_FULL_SEASON',no_training=True))
 print('COMPLETE CASE_GATE',effect,'PRESERVED_JUNE',preserved,flush=True)
except Exception:
 put(O/'failure.json',dict(error=traceback.format_exc()));raise
