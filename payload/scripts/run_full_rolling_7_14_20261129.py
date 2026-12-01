import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
from datetime import date,timedelta
import json,time,traceback,gc
import pandas as pd
from rolling_native_engine_20261129 import Native,R
O=R/'results/full_season_rolling_7_14_20261129';O.mkdir(exist_ok=True)
def put(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2),encoding='utf-8');temp.replace(path)
def gate(v,b):return v['yield_kg_ha']>=b['yield_kg_ha']-1e-7 and v['irrigation']<=b['irrigation'] and v['nitrogen']<=b['nitrogen']
results=[]
for year in [2023,2014,2015,2016]:
 try:
  base_engine=Native(O/str(year)/'controls',year)
  # Initial action-state date is fixed by DSSAT; known from existing same-model control logs.
  oldpath=R/('five_site_masked_r3_forecast/runs_root_balance_20261128/DQN/HL/smoke/control/decisions.json' if year==2023 else f'five_site_masked_r3_forecast/runs_conservative_reduce_20261128/DQN/HL/remaining/{year}/control/decisions.json')
  old=json.loads(oldpath.read_text());start=date.fromisoformat(old[0]['date']);baseline=base_engine.rollout('original',base_engine.actual_root,{},start)
  assert baseline['status']=='ok';check=old[-1].get('raw_state',{})
  expected=5886.4263916015625 if year==2023 else float(pd.read_csv(next(oldpath.parent.rglob('validation.csv'))).iloc[0].final_grnwt)
  assert abs(baseline['yield_kg_ha']-expected)<1e-5
  originals=json.loads((R/baseline['records_path']).read_text());assert [x['applied'] for x in originals]==[x['applied'] for x in old]
  rain=base_engine.rollout('rain7',base_engine.actual_root,{},start,rule='rain7');assert rain['status']=='ok'
  for arm,val in [('original',baseline),('rain7',rain)]:results.append(dict(year=year,arm=arm,**{k:val[k] for k in ['yield_kg_ha','irrigation','nitrogen','ETCP','WP_ET','score','irrigation_events']}))
  for arm,perfect in [('no_future_forecast',False),('perfect_7_14',True)]:
   E=Native(O/str(year)/arm,year);E.match_start=min(start,date(year,5,1));prefix={};committed=[];today=start;mode=0;plan=None;day_index=0
   while True:
    mem=dict(x.split(':',1) for x in Path('/proc/meminfo').read_text().splitlines())
    while int(mem['MemAvailable'].split()[0])<2097152:
     print('WAIT MEMORY',flush=True);time.sleep(30);mem=dict(x.split(':',1) for x in Path('/proc/meminfo').read_text().splitlines())
    daily=E.out/'days'/f'{today:%Y%m%d}.json'
    if daily.exists():
     saved=json.loads(daily.read_text());rec=saved['committed'];mode=saved['mode'];plan=saved['plan']
    else:
     expected_state=committed[-1]['after'] if committed else None
     if day_index%14==0:
      root,wm=E.forecast(today,14 if perfect else 0,f'plan_{day_index:03d}')
      candidates=[E.rollout(f'p{day_index:03d}_m{m}',root,prefix,today,mode=m,expected=expected_state) for m in [0,1,2,3]];assert all(v['status']=='ok' for v in candidates)
      base=candidates[0];eligible=[v for v in candidates if gate(v,base)];chosen=min(eligible,key=lambda v:(v['irrigation'],-v['yield_kg_ha'],v['mode']));mode=chosen['mode'];plan=dict(update=today.isoformat(),mode=mode,weather=wm,predictions=[dict(mode=v['mode'],yield_kg_ha=v['yield_kg_ha'],irrigation=v['irrigation'],eligible=gate(v,base)) for v in candidates])
      put(E.out/'plans'/f'{today:%Y%m%d}.json',plan)
     root,wm=E.forecast(today,7 if perfect else 0,f'short_{day_index:03d}')
     auto=E.rollout(f'd{day_index:03d}_auto',root,prefix,today,mode=mode,days=7,expected=expected_state);assert auto['status']=='ok';options=[auto];auto_dose=auto['first_step']['applied']//4*15
     if auto['irrigation_window']>0:
      for dose in auto['first_step']['legal_doses']:
       if dose==auto_dose:continue
       v=E.rollout(f'd{day_index:03d}_i{dose}',root,prefix,today,mode=mode,days=7,first=dose,expected=expected_state)
       if v['status']=='ok':options.append(v)
     else:E.counters['dominated_skips']+=len(auto['first_step']['legal_doses'])-1
     feasible=[v for v in options if v['stress_sum']<=auto['stress_sum']+1e-8 and v['end_state']['biomass']>=auto['end_state']['biomass']-1e-8 and v['end_state']['AW']>=auto['end_state']['AW']-1e-5 and v['irrigation_window']<=auto['irrigation_window']]
     assert feasible;chosen=min(feasible,key=lambda v:(v['irrigation_window'],-v['end_state']['biomass'],v['first_step']['applied']))
     rec=chosen['first_step'];saved=dict(date=today.isoformat(),mode=mode,plan=plan,weather=wm,selected=chosen['name'],options=[dict(name=v['name'],current_mm=v['first_step']['applied']//4*15,water7=v['irrigation_window'],stress7=v['stress_sum'],AW7=v['end_state']['AW'],biomass7=v['end_state']['biomass']) for v in options],committed=rec);put(daily,saved)
    assert rec['date']==today.isoformat()
    original_today=next((v for v in originals if v['date']==rec['date']),None)
    smoke_name='first_day' if day_index==0 else ('first_changed_day' if original_today and original_today['applied']!=rec['applied'] else None)
    if smoke_name and not (E.out/(smoke_name+'_smoke.json')).exists():
     actual_step=E.rollout('smoke_'+smoke_name,E.actual_root,prefix,today,days=1,first=rec['applied']//4*15,expected=committed[-1]['after'] if committed else None)
     assert actual_step['status']=='ok' and E.same(actual_step['first_step']['before'],rec['before']) and E.same(actual_step['first_step']['after'],rec['after'])
     put(E.out/(smoke_name+'_smoke.json'),dict(status='PASS',date=today.isoformat(),predicted_first_step_matches_actual=True))
    prefix[rec['date']]=rec['applied'];committed.append(rec)
    put(O/'progress.json',dict(year=year,arm=arm,date=today.isoformat(),days_committed=len(committed),plans=len(list((E.out/'plans').glob('*.json'))),irrigation_executed=sum(v//4*15 for v in prefix.values()),counters=E.counters))
    if day_index%14==0:print('PROGRESS',year,arm,today,mode,len(committed),flush=True)
    if rec['done']:break
    today+=timedelta(days=1);day_index+=1;assert day_index<250
   # Ground truth: run the entire actually executed action history on real weather, independently.
   final=E.rollout('actual_verification',E.actual_root,prefix,today+timedelta(days=1));assert final['status']=='ok';real=json.loads((R/final['records_path']).read_text());assert len(real)==len(committed)
   assert all(a['date']==b['date'] and a['applied']==b['applied'] and E.same(a['before'],b['before']) and E.same(a['after'],b['after']) for a,b in zip(real,committed))
   put(E.out/'verification.json',dict(status='PASS',days=len(real),daily_first_step_matches_actual_replay=True,forecasts_only_first_step_executed=True,model_retrained=False,counters=E.counters))
   row=dict(year=year,arm=arm,**{k:final[k] for k in ['yield_kg_ha','irrigation','nitrogen','ETCP','WP_ET','score','irrigation_events']});results.append(row);pd.DataFrame(results).to_csv(O/'comparison.csv',index=False);print('ARM COMPLETE',row,flush=True);del E;gc.collect()
  del base_engine;gc.collect()
 except Exception:
  put(O/'failure.json',dict(year=year,error=traceback.format_exc()));raise
pd.DataFrame(results).to_csv(O/'comparison.csv',index=False);put(O/'status.json',dict(status='complete',years=[2023,2014,2015,2016],arms=4,no_training=True));print('ALL ROLLING YEARS COMPLETE',flush=True)
