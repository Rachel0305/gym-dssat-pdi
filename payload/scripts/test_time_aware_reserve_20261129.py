from pathlib import Path
from datetime import date,timedelta
import json,subprocess
import pandas as pd
R=Path(__file__).resolve().parents[1];P=R/'results/two_layer_7_14_pilot_20261129';S=P/'attempt3_seasonal_thresholds';B=P/'attempt4_time_aware_reserve';B.mkdir(exist_ok=True)
decision=json.loads((S/'decision.json').read_text());outer=decision['outer'];design=json.loads((S/'design.json').read_text());t0=date.fromisoformat(design['t0']);deadline=t0+timedelta(days=6)
trajectory=json.loads((S/'branches'/outer['name']/'decisions.json').read_text());forecast_end=date.fromisoformat(trajectory[-1]['date']);remaining=(forecast_end-t0).days
target=next(x for x in trajectory if x['date']==deadline.isoformat())['after'];assert remaining>7,'This smoke only validates the beyond-window case'
rows=[]
for dose in [45,30]:
 v=json.loads((S/'branches'/f'inner_{dose}'/'result.json').read_text());ib=json.loads((S/'branches/inner_45/result.json').read_text())
 proxy=v['status']=='ok' and v['stress_sum']<=ib['stress_sum']+1e-8 and v['end_state']['biomass']>=ib['end_state']['biomass']-1e-8
 reserve=v['end_state']['AW_mm']>=target['AW_mm']-1e-5
 rows.append(dict(first_mm=dose,remaining_days_predicted=remaining,predicted_terminal_date=forecast_end.isoformat(),horizon_end=deadline.isoformat(),AW_at_7day=v['end_state']['AW_mm'],upper_plan_AW_target=target['AW_mm'],AW_margin=v['end_state']['AW_mm']-target['AW_mm'],proxy_pass=proxy,reserve_pass=reserve,combined_pass=proxy and reserve,irrigation_7day=v['irrigation']))
safe=[x for x in rows if x['combined_pass']];assert safe;chosen=min(safe,key=lambda x:x['irrigation_7day'])
old=min([x for x in rows if x['proxy_pass']],key=lambda x:x['irrigation_7day'])
(B/'decision_before_actual_evaluation.json').write_text(json.dumps(dict(t0=t0.isoformat(),predicted_remaining_days=remaining,predicted_end=forecast_end.isoformat(),end_date_is_simulated_not_observed=True,old_selected_mm=old['first_mm'],time_only_without_reserve_selected_mm=old['first_mm'],reserve_selected_mm=chosen['first_mm'],candidate_rows=rows,actual_future_yield_used=False,network_input_changed=False),indent=2))
pd.DataFrame(rows).to_csv(B/'candidate_reserve_check.csv',index=False)
name='time_reserve_actual_cycle';p=S/'branches'/name/'result.json'
if not p.exists():
 cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-w','/workspaces/gym-dssat-pdi','nifty_taussig','/opt/gym_dssat_pdi/bin/python','scripts/two_layer_stage_branch_20261129.py',name,'actual',str(outer['mode']),'0',str(chosen['first_mm'])]
 with (B/'actual_replay.log').open('a',encoding='utf-8') as f:subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
results=[]
for arm,path in [('baseline',S/'branches/control_actual'),('old_proxy',S/'branches/selected_actual_cycle'),('remaining_time_and_reserve',S/'branches'/name)]:
 v=json.loads((path/'result.json').read_text());rec=json.loads((path/'decisions.json').read_text());results.append(dict(arm=arm,yield_kg_ha=rec[-1]['after']['grain'],irrigation_mm=v['irrigation'],nitrogen_kg_ha=v['nitrogen'],source=str(path.relative_to(R))))
df=pd.DataFrame(results);df.to_csv(B/'actual_comparison.csv',index=False);base=results[0];new=results[-1]
base_actions=json.loads((S/'branches/control_actual/decisions.json').read_text());new_actions=json.loads((S/'branches'/name/'decisions.json').read_text());assert [x['date'] for x in base_actions]==[x['date'] for x in new_actions]
differences=sum(a['applied']!=b['applied'] for a,b in zip(base_actions,new_actions))
audit=dict(status='complete',strict_pass=new['yield_kg_ha']>=base['yield_kg_ha'] and new['irrigation_mm']<=base['irrigation_mm'] and new['nitrogen_kg_ha']<=base['nitrogen_kg_ha'],yield_delta=new['yield_kg_ha']-base['yield_kg_ha'],water_delta=new['irrigation_mm']-base['irrigation_mm'],action_difference_days_vs_baseline=differences,new_simulations=1,network_retrained=False,remaining_days=remaining,causal_time_feature_benefit_established=False,independent_validation=False)
(B/'audit.json').write_text(json.dumps(audit,indent=2));print(pd.DataFrame(rows).to_string(index=False));print(df.to_string(index=False));print(audit)
