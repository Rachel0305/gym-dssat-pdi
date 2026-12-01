import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,subprocess
import pandas as pd
R=Path(__file__).resolve().parents[1];OLD=R/'results/time_reserve_other_years_20261129';O=R/'results/yield_first_7_14_other_years_20261129';O.mkdir(exist_ok=True)
# Only the forecast policy-execution consistency worker is new.
s=(R/'scripts/time_reserve_year_branch_20261129.py').read_text(encoding='utf-8-sig').replace("R/'results/time_reserve_other_years_20261129'/str(year)","R/'results/yield_first_7_14_other_years_20261129'/str(year)")
s=s.replace("((weather=='forecast' and horizon==0) or dt<=end)","dt<=end")
entry=R/'scripts/yield_first_execution_branch_20261129.py'
if not entry.exists():entry.write_text(s,encoding='utf-8')
def read_branch(path):
 v=json.loads((path/'result.json').read_text());d=json.loads((path/'decisions.json').read_text());assert v['status']=='ok';v['yield_raw']=d[-1]['after']['grain'];return v,d
def passes(v,b):return v['yield_raw']>=b['yield_raw']-1e-7 and v['irrigation']<=b['irrigation'] and v['nitrogen']<=b['nitrogen']
rows=[];gates=[];decisions=[]
for year in [2014,2015,2016]:
 B=O/str(year);B.mkdir(exist_ok=True);previous=OLD/str(year);design=json.loads((previous/'design.json').read_text());(B/'design.json').write_text(json.dumps(design,indent=2))
 forecasts=[]
 for mode in [0,1,2,3]:
  p=previous/'branches'/f'outer_{mode}';v,d=read_branch(p);forecasts.append(v)
 base=forecasts[0];eligible=[]
 for v in forecasts:
  yp=v['yield_raw']>=base['yield_raw']-1e-7;ip=v['irrigation']<=base['irrigation'];np=v['nitrogen']<=base['nitrogen'];feasible=yp and ip and np
  improvement=v['irrigation']<base['irrigation'] or v['yield_raw']>base['yield_raw']+1e-7
  gates.append(dict(year=year,mode=v['mode'],yield_predicted=v['yield_raw'],base_yield_predicted=base['yield_raw'],water_predicted=v['irrigation'],base_water_predicted=base['irrigation'],yield_pass=yp,water_pass=ip,n_pass=np,eligible=feasible,improvement=improvement))
  if v['mode']!=0 and feasible and improvement:eligible.append(v)
 eligible.sort(key=lambda v:(v['irrigation'],-v['yield_raw'],v['mode']))
 chosen=None;checks=[];reason='no qualifying improvement; retain original policy'
 for candidate in eligible:
  mode=candidate['mode'];trajectory=json.loads((previous/'branches'/candidate['name']/'decisions.json').read_text());deadline=(pd.Timestamp(design['t0'])+pd.Timedelta(days=6)).date().isoformat();target=next(x for x in trajectory if x['date']==deadline)['after']['AW_mm'];dose=design['first_original_mm'];inner=[]
  # Cached short branches were computed for the previous TOPSIS choice only.
  oldchoice=json.loads((previous/'decision_before_actual.json').read_text())['outer']['mode']
  for first in [dose,max(0,dose-15)]:
   if mode==oldchoice:path=previous/'branches'/f'inner_{first}'
   else:
    path=B/'branches'/f'inner_mode{mode}_{first}'
    if not (path/'result.json').exists():
     cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-w','/workspaces/gym-dssat-pdi','nifty_taussig','/opt/gym_dssat_pdi/bin/python',entry.relative_to(R).as_posix(),str(year),path.name,'forecast',str(mode),'7',str(first)]
     with (B/'replay.log').open('a',encoding='utf-8') as f:subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
   v=json.loads((path/'result.json').read_text());inner.append(v)
  ib=inner[0];safe=[v for v in inner if v['status']=='ok' and v['stress_sum']<=ib['stress_sum']+1e-8 and v['end_state']['biomass']>=ib['end_state']['biomass']-1e-8 and v['end_state']['AW_mm']>=target-1e-5]
  for iv in sorted(safe,key=lambda v:(v['irrigation'],-v['end_state']['biomass'])):
   name=f'forecast_execution_mode{mode}_first{iv["first"]}';p=B/'branches'/name
   if not (p/'result.json').exists():
    cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-w','/workspaces/gym-dssat-pdi','nifty_taussig','/opt/gym_dssat_pdi/bin/python',entry.relative_to(R).as_posix(),str(year),name,'forecast',str(mode),'0',str(iv['first'])]
    with (B/'replay.log').open('a',encoding='utf-8') as f:subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
   execution,_=read_branch(p);ok=passes(execution,base);checks.append(dict(mode=mode,first=iv['first'],predicted_executed_yield=execution['yield_raw'],predicted_executed_water=execution['irrigation'],base_yield=base['yield_raw'],base_water=base['irrigation'],pass_gate=ok))
   if ok:chosen=dict(mode=mode,first=iv['first']);reason='passed seasonal, short-term and actual-policy forecast gates';break
  if chosen:break
 decision=dict(year=year,chosen=chosen,reason=reason,checks=checks,actual_future_yield_used=False,fallback=chosen is None)
 (B/'decision_before_actual.json').write_text(json.dumps(decision,indent=2));decisions.append(decision)
 # Only now read actual validation results; selection above is forecast-only.
 baseline,bd=read_branch(previous/'branches/baseline')
 if chosen is None:actual,ad=baseline,bd;source=previous/'branches/baseline'
 else:
  mode,first=chosen['mode'],chosen['first'];source=previous/'branches'/f'actual_first_{first}'
  cached=json.loads((source/'result.json').read_text()) if (source/'result.json').exists() else {}
  if cached.get('mode')!=mode or cached.get('first')!=first:
   source=B/'branches'/f'actual_mode{mode}_first{first}'
   if not (source/'result.json').exists():
    cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-w','/workspaces/gym-dssat-pdi','nifty_taussig','/opt/gym_dssat_pdi/bin/python',entry.relative_to(R).as_posix(),str(year),source.name,'actual',str(mode),'0',str(first)]
    with (B/'replay.log').open('a',encoding='utf-8') as f:subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
  actual,ad=read_branch(source)
 assert [x['date'] for x in ad]==[x['date'] for x in bd]
 row=dict(year=year,baseline_yield=baseline['yield_raw'],new_yield=actual['yield_raw'],yield_delta=actual['yield_raw']-baseline['yield_raw'],baseline_water=baseline['irrigation'],new_water=actual['irrigation'],water_delta=actual['irrigation']-baseline['irrigation'],nitrogen=actual['nitrogen'],strict_actual_pass=passes(actual,baseline),fallback=chosen is None,changed_action_days=sum(a['applied']!=b['applied'] for a,b in zip(ad,bd)),actual_source=str(source.relative_to(R)))
 rows.append(row);print(row,flush=True);pd.DataFrame(rows).to_csv(O/'comparison.csv',index=False)
pd.DataFrame(gates).to_csv(O/'forecast_candidate_gates.csv',index=False);(O/'decisions.json').write_text(json.dumps(decisions,indent=2));(O/'audit.json').write_text(json.dumps(dict(years=[2014,2015,2016],parameters_unchanged_except_priority_and_execution_consistency=True,no_training=True,selection_uses_actual_future_yield=False,all_actual_pass=all(x['strict_actual_pass'] for x in rows),actual_saving_years=sum(x['strict_actual_pass'] and x['water_delta']<0 for x in rows)),indent=2))
