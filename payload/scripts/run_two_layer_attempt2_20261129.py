from pathlib import Path
import subprocess,json
import pandas as pd
R=Path(__file__).resolve().parents[1];B=R/'results/two_layer_7_14_pilot_20261129/attempt2_qc'
def run(name,weather='forecast',mode=0,horizon=0,first=-1):
 p=B/'branches'/name/'result.json'
 if not p.exists():
  cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-w','/workspaces/gym-dssat-pdi','nifty_taussig','/opt/gym_dssat_pdi/bin/python','scripts/two_layer_native_branch_attempt2_20261129.py',name,weather,str(mode),str(horizon),str(first)]
  with (B/(name+'.log')).open('a',encoding='utf-8') as f:subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
 v=json.loads(p.read_text());print(name,v,flush=True);return v
c=run('control_actual','actual');c2=run('control_actual_repeat','actual')
assert c['status']==c2['status']=='ok' and c['yield_kg_ha']==c2['yield_kg_ha'] and abs(c['yield_kg_ha']-5886.426392)<1 and c['irrigation']==105
a=json.loads((B/'branches/control_actual/decisions.json').read_text());b=json.loads((B/'branches/control_actual_repeat/decisions.json').read_text());assert a==b
(B/'smoke_gate.json').write_text(json.dumps(dict(status='PASS',identical_full_history_and_states=True,baseline_yield=c['yield_kg_ha'],baseline_water=c['irrigation']),indent=2))
outer=[run('outer_'+str(m),mode=m) for m in [0,-15,15]];pd.DataFrame(outer).to_csv(B/'outer_candidates.csv',index=False)
base=outer[0];assert base['status']=='ok' and base['yield_kg_ha']>0, 'Invalid zero-yield forecast baseline; stop optimization'
feasible=[v for v in outer if v['status']=='ok' and v['yield_kg_ha']>=base['yield_kg_ha'] and v['irrigation']<=base['irrigation'] and v['nitrogen']<=base['nitrogen']]
chosen=min(feasible,key=lambda v:(v['irrigation'],-v['yield_kg_ha'],abs(v['mode'])))
inner=[run(f'inner_{dose}',mode=chosen['mode'],horizon=7,first=dose) for dose in [45,30]]
# Original action at this event is 45mm, so higher-dose action is already at its legal maximum.
ib=inner[0];assert ib['status']=='ok'
safe=[v for v in inner if v['status']=='ok' and v['stress_sum']<=ib['stress_sum']+1e-8 and v['end_state']['biomass']>=ib['end_state']['biomass']-1e-8]
picked=min(safe,key=lambda v:(v['irrigation'],-v['end_state']['biomass']))
(B/'decision.json').write_text(json.dumps(dict(outer=chosen,inner=picked,decision_uses_actual_terminal_yield=False,scope='single 14-day cycle; not full-season rolling controller'),indent=2))
final=run('selected_actual_cycle','actual',mode=chosen['mode'],first=picked['first'])
pd.DataFrame(inner).to_csv(B/'inner_candidates.csv',index=False)
result=dict(baseline=c,selected=final,yield_delta=final.get('yield_kg_ha',0)-c['yield_kg_ha'],water_delta=final.get('irrigation',0)-c['irrigation'],strict_pass=final['status']=='ok' and final['yield_kg_ha']>=c['yield_kg_ha'] and final['irrigation']<=c['irrigation'],single_cycle=True,not_paper_full_reproduction=True)
(B/'pilot_result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
