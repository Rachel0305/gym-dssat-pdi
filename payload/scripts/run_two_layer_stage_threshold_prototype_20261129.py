from pathlib import Path
import json,shutil,subprocess
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1];P=R/'results/two_layer_7_14_pilot_20261129';B=P/'attempt3_seasonal_thresholds';B.mkdir(exist_ok=True)
design=json.loads((P/'attempt2_qc/design.json').read_text());design['outer_decision_variables']={'1':.3,'2':.5,'3':.7};design['outer_scope']='full seasonal planning, execute only next 14 days';(B/'design.json').write_text(json.dumps(design,indent=2))
for name in ['control_actual','control_actual_repeat']:
 dest=B/'branches'/name;dest.mkdir(parents=True,exist_ok=True)
 for filename in ['result.json','decisions.json','Summary.OUT']:
  if not (dest/filename).exists():shutil.copy2(P/'branches'/name/filename,dest/filename)
s=(R/'scripts/two_layer_native_branch_20261129.py').read_text(encoding='utf-8-sig').replace("B=R/'results/two_layer_7_14_pilot_20261129'","B=R/'results/two_layer_7_14_pilot_20261129/attempt3_seasonal_thresholds'")
s=s.replace("   assert original%4==0,f'Unexpected N recommendation {dt}: {original}'","   proposed_n=original%4*40 # N execution remains fixed at baseline zero")
s=s.replace("   if dt<=end and dose>0:dose=max(0,min(45,dose+mode))", """   if mode in [1,2,3] and ((weather=='forecast' and horizon==0) or dt<=end):
    theta={1:.3,2:.5,3:.7}[mode]
    sw,ll,dul,depth=[np.asarray(raw[k],float).ravel() for k in ['sw','ll','dul','dlayr']]
    root=float(raw['rtdep']);weights=np.minimum(depth,np.maximum(0,root-np.r_[0,np.cumsum(depth[:-1])]))*10
    taw=float(np.dot(dul-ll,weights));aw=float(np.dot(np.clip(sw-ll,0,dul-ll),weights))
    legal=[i for i in [0,15,30,45] if mask[i//15*4]]
    need=max(0,.8*taw-aw)
    if taw>0 and aw/taw<1-theta:
     candidates=[i for i in legal if i>=min(45,need)]
     dose=min(candidates) if candidates else max(legal)
    else:dose=0
""")
entry=R/'scripts/two_layer_stage_branch_20261129.py'
if not entry.exists():entry.write_text(s,encoding='utf-8')
def run(name,weather='forecast',mode=0,horizon=0,first=-1):
 p=B/'branches'/name/'result.json'
 if not p.exists():
  cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-w','/workspaces/gym-dssat-pdi','nifty_taussig','/opt/gym_dssat_pdi/bin/python',entry.relative_to(R).as_posix(),name,weather,str(mode),str(horizon),str(first)]
  with (B/(name+'.log')).open('a',encoding='utf-8') as f:subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
 v=json.loads(p.read_text());print(name,v,flush=True);return v
outer=[run(f'outer_{m}',mode=m) for m in [0,1,2,3]];valid=[v for v in outer if v['status']=='ok'];assert len(valid)==4
for v in valid:v['pareto']=not any(w['irrigation']<=v['irrigation'] and w['yield_kg_ha']>=v['yield_kg_ha'] and w['WP_ET']>=v['WP_ET'] and (w['irrigation']<v['irrigation'] or w['yield_kg_ha']>v['yield_kg_ha'] or w['WP_ET']>v['WP_ET']) for w in valid)
front=[v for v in valid if v['pareto'] and v['yield_kg_ha']>0];assert front,'No positive-yield seasonal planning candidate; stop'
if len(front)==1:chosen=front[0];weights=np.array([1/3]*3)
else:
 x=np.array([[v['yield_kg_ha'],v['WP_ET'],1/(1+v['irrigation'])] for v in front]);norm=x/np.maximum(x.sum(axis=0),1e-12);ent=-np.sum(np.where(norm>0,norm*np.log(np.maximum(norm,1e-12)),0),axis=0)/np.log(len(front));weights=(1-ent)/max(sum(1-ent),1e-12)
 z=x/np.maximum(np.linalg.norm(x,axis=0),1e-12)*weights;ideal=z.max(axis=0);worst=z.min(axis=0);distplus=np.linalg.norm(z-ideal,axis=1);distminus=np.linalg.norm(z-worst,axis=1);scores=distminus/np.maximum(distplus+distminus,1e-12)
 for v,score in zip(front,scores):v['TOPSIS']=float(score)
 chosen=max(front,key=lambda v:(v['TOPSIS'],v['yield_kg_ha'],-v['irrigation']))
pd.DataFrame(valid).to_csv(B/'outer_candidates.csv',index=False)
inner=[run(f'inner_{dose}',mode=chosen['mode'],horizon=7,first=dose) for dose in [45,30]];ib=inner[0]
safe=[v for v in inner if v['status']=='ok' and v['stress_sum']<=ib['stress_sum']+1e-8 and v['end_state']['biomass']>=ib['end_state']['biomass']-1e-8];assert safe
picked=min(safe,key=lambda v:(v['irrigation'],-v['end_state']['biomass']));pd.DataFrame(inner).to_csv(B/'inner_candidates.csv',index=False)
(B/'decision.json').write_text(json.dumps(dict(outer=chosen,inner=picked,TOPSIS_weights=weights.tolist(),future_actual_yield_used=False),indent=2))
actual=run('selected_actual_cycle','actual',mode=chosen['mode'],first=picked['first']);baseline=json.loads((B/'branches/control_actual/result.json').read_text())
result=dict(baseline=baseline,selected=actual,yield_delta=actual['yield_kg_ha']-baseline['yield_kg_ha'],water_delta=actual['irrigation']-baseline['irrigation'],strict_pass=actual['yield_kg_ha']>=baseline['yield_kg_ha'] and actual['irrigation']<=baseline['irrigation'],scope='one 14-day cycle only',thresholds_are_smoke_grid_not_calibrated=True)
(B/'pilot_result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
