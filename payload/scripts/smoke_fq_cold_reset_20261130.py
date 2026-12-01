from datetime import date,timedelta
from original_rolling_multisite_engine_20261130 import MultiNative,O,R,get,put
out=[]
for mapping in get(O/'diagnostics/FQ_warm_archive_map.json'):
 method=mapping['method'];old=R/mapping['archive'].replace('\\','/');ds=[get(p) for p in sorted((old/'days').glob('*.json'))];last=ds[-1];today=date.fromisoformat(last['date'])+timedelta(days=1);prefix={v['date']:v['committed']['applied'] for v in ds}
 e=MultiNative('FQ',method,2023,O/'diagnostics/FQ_cold_fixed_smoke'/method);e.start=date.fromisoformat(ds[0]['date'])
 actual=e.rollout('actual_step',e.actual_root,prefix,today,days=1);w,wm=e.forecast(today,7);forecast=e.rollout('forecast_step',w,prefix,today,days=1,expected=actual['first_step']['before']);assert actual['status']==forecast['status']=='ok';assert actual['first_step']['applied']==forecast['first_step']['applied'] and e.same(actual['first_step']['after'],forecast['first_step']['after'])
 base=e.rollout('baseline_cold',e.actual_root,{},date(2023,1,1));warm=get(old/'branches/original/result.json');assert base['status']=='ok'
 row=dict(method=method,date=str(today),first_step_states_match=True,baseline_yield_delta=base['yield_kg_ha']-warm['yield_kg_ha'],baseline_I_delta=base['irrigation']-warm['irrigation'],baseline_N_delta=base['nitrogen']-warm['nitrogen']);assert abs(row['baseline_yield_delta'])<1e-5 and row['baseline_I_delta']==row['baseline_N_delta']==0;out.append(row);print('PASS',row,flush=True)
put(O/'diagnostics/FQ_cold_fixed_smoke/smoke_pass.json',dict(status='PASS',models=4,checks=out,package_modified=False,controller_rules_modified=False,state_tolerance_modified=False))
