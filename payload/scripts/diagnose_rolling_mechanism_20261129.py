"""Read-only audit of saved rolling decisions; no DSSAT launch or policy changes."""
from pathlib import Path
from datetime import date,timedelta
import json,hashlib
import pandas as pd
R=Path(__file__).resolve().parents[1]
SRC=R/'results/full_season_rolling_7_14_20261129'
OUT=R/'results/rolling_mechanism_diagnosis_20261129';OUT.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def mm(r):return r['applied']//4*15
def weather(p):
 out={}
 for line in p.read_text(encoding='utf-8-sig').splitlines():
  t=line.split()
  if len(t)>=5 and len(t[0])==7 and t[0].isdigit():
   d=date(int(t[0][:4]),1,1)+timedelta(days=int(t[0][4:])-1)
   out[d]=tuple(map(float,t[1:5]))
 return out
rows=[];plans=[];checks=[]
for year in [2014,2015,2016,2023]:
 actual_w=weather(R/f'DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL{year%100:02d}01.WTH')
 orig=read(SRC/str(year)/'controls/branches/original/decisions.json');original_water=sum(map(mm,orig))
 for arm in ['no_future_forecast','perfect_7_14']:
  root=SRC/str(year)/arm
  actual=read(root/'branches/actual_verification/decisions.json');bydate={v['date']:v for v in actual}
  assert read(root/'verification.json')['status']=='PASS'
  for fp in sorted((root/'plans').glob('*.json')):
   p=read(fp);chosen=next(v for v in p['predictions'] if v['mode']==p['mode']);base=p['predictions'][0]
   plans.append(dict(year=year,arm=arm,date=p['update'],mode=p['mode'],predicted_yield=chosen['yield_kg_ha'],reference_yield=base['yield_kg_ha'],predicted_water=chosen['irrigation'],reference_water=base['irrigation'],original_season_water=original_water,predicted_total_exceeds_original=chosen['irrigation']>original_water,local_gate_pass=chosen['yield_kg_ha']>=base['yield_kg_ha']-1e-7 and chosen['irrigation']<=base['irrigation']))
  for fp in sorted((root/'days').glob('*.json')):
   v=read(fp);c=v['committed'];today=date.fromisoformat(v['date']);options=v['options'];auto=next(x for x in options if x['name'].endswith('_auto'));sel=next(x for x in options if x['name']==v['selected'])
   feasible=[x for x in options if x['stress7']<=auto['stress7']+1e-8 and x['biomass7']>=auto['biomass7']-1e-8 and x['AW7']>=auto['AW7']-1e-5 and x['water7']<=auto['water7']]
   chosen=min(feasible,key=lambda x:(x['water7'],-x['biomass7'],x['current_mm']))
   assert chosen['name']==sel['name']
   pred=read(root/'branches'/v['selected']/'decisions.json');future_all=[x for x in pred if x['date']>=v['date']];future=[x for x in future_all if x['date'] in bydate];window=[bydate[x['date']] for x in future];assert future
   actual_water=sum(map(mm,window));actual_stress=sum(x['after']['stress'] for x in window);last=window[-1]['after'];end=read(root/'branches'/v['selected']/'result.json')['end_state']
   rain=sum(actual_w[today+timedelta(days=k)][3] for k in range(7));raw=c['before'];r=dict(year=year,arm=arm,date=v['date'],mode=v['mode'],proposal_mm=c['proposal']//4*15,plan_first_mm=auto['current_mm'],executed_mm=mm(c),AW=raw['AW'],TAW=raw['TAW'],AW_fraction=raw['AW']/raw['TAW'] if raw['TAW'] else None,root_cm=raw['root'],stress_before=raw['stress'],rain7_mm=rain,predicted_water7=sel['water7'],actual_water7=actual_water,predicted_stress7=sel['stress7'],actual_stress7=actual_stress,predicted_AW7=sel['AW7'],actual_AW7=last['AW'],predicted_biomass7=sel['biomass7'],actual_biomass7=last['biomass'],predicted_grain7=end['grain'],actual_grain7=last['grain'],future_action_differences=sum(a['applied']!=b['applied'] for a,b in zip(future,window)),local_gate_pass=True,option_count=len(options),selected=v['selected'])
   r.update(predicted_days=len(future_all),aligned_days=len(future),actual_ended_before_predicted=len(future)<len(future_all),predicted_water7=sum(map(mm,future)),predicted_stress7=sum(x['after']['stress'] for x in future),predicted_AW7=future[-1]['after']['AW'],predicted_biomass7=future[-1]['after']['biomass'],predicted_grain7=future[-1]['after']['grain'])
   rows.append(r)
  for fp in (root/'weather').glob('*/provenance.json'):
   p=read(fp);wfile=R/p['forecast_file'];w=weather(wfile);cut=date.fromisoformat(p['known_through']);h=p['horizon_days'];t=date.fromisoformat(p['today'])
   assert (cut-t).days==(h-1 if h else 0);assert hashlib.sha256(wfile.read_bytes()).hexdigest()==p['sha256']
   assert all(w[d]==actual_w[d] for d in actual_w if d<=cut)
   analogue=weather(R/f'DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL/CNHL{p["analogue_year"]%100:02d}01.WTH')
   assert all(w[d]==analogue[date(p['analogue_year'],d.month,d.day)] for d in actual_w if d>cut)
   checks.append(dict(year=year,arm=arm,forecast=p['forecast_file'],known_through=str(cut),horizon=h,status='PASS'))
d=pd.DataFrame(rows);p=pd.DataFrame(plans)
d.to_csv(OUT/'daily_decision_audit.csv',index=False);p.to_csv(OUT/'planning_gate_audit.csv',index=False);pd.DataFrame(checks).to_csv(OUT/'weather_information_audit.csv',index=False)
summary=[]
for (y,a),g in d.groupby(['year','arm']):
 ps=p[(p.year==y)&(p.arm==a)]
 summary.append(dict(year=y,arm=a,days=len(g),overrides=int((g.executed_mm!=g.proposal_mm).sum()),additions=int((g.executed_mm>g.proposal_mm).sum()),reductions=int((g.executed_mm<g.proposal_mm).sum()),short_layer_overrides=int((g.executed_mm!=g.plan_first_mm).sum()),plans=len(ps),plans_above_original_water=int(ps.predicted_total_exceeds_original.sum()),windows_future_actions_changed=int((g.future_action_differences>0).sum()),windows_actual_stress_above_prediction=int((g.actual_stress7>g.predicted_stress7+1e-6).sum()),windows_actual_AW_below_prediction=int((g.actual_AW7<g.predicted_AW7-1e-5).sum()),windows_actual_biomass_below_prediction=int((g.actual_biomass7<g.predicted_biomass7-1e-6).sum())))
s=pd.DataFrame(summary);s.to_csv(OUT/'mechanism_summary.csv',index=False)
audit=dict(status='PASS',daily_records=len(d),planning_records=len(p),weather_files=len(checks),local_selection_reproduced=True,weather_hash_and_no_future_leak_pass=True,all_actual_trajectory_verifications_pass=True)
(OUT/'audit.json').write_text(json.dumps(audit,indent=2));print(audit);print(s.to_string(index=False));print('\nPERFECT OVERRIDES\n',d[(d.arm=='perfect_7_14')&(d.executed_mm!=d.proposal_mm)][['year','date','proposal_mm','plan_first_mm','executed_mm','AW_fraction','rain7_mm','predicted_water7','actual_water7','future_action_differences']].to_string(index=False))
