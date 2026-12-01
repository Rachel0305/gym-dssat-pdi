import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
from datetime import date,timedelta
import json,sys,shutil,subprocess,traceback,hashlib
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1];O=R/'results/time_reserve_other_years_20261129';O.mkdir(exist_ok=True);sys.path.insert(0,str(R/'five_site_masked_r3_forecast'))
from forecast_rain import read_wth_rows
src=R/'DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL'
# One new parameterized worker, original scripts stay unchanged.
s=(R/'scripts/two_layer_stage_branch_20261129.py').read_text(encoding='utf-8-sig')
s=s.replace("B=R/'results/two_layer_7_14_pilot_20261129/attempt3_seasonal_thresholds'","year=int(sys.argv[1]);B=R/'results/time_reserve_other_years_20261129'/str(year)")
s=s.replace('name,weather,mode,horizon,first=sys.argv[1:]','name,weather,mode,horizon,first=sys.argv[2:]')
s=s.replace("R/'five_site_masked_r3_forecast/runs_root_balance_20261128/DQN/HL/smoke/control/decisions.json'","R/design['prefix_path']")
s=s.replace("station,2023,3,'two_layer_'","station,year,3,'two_layer_'")
entry=R/'scripts/time_reserve_year_branch_20261129.py'
if not entry.exists():entry.write_text(s,encoding='utf-8')
def dtw(a,b):
 n=len(a);p=np.full(n+1,np.inf);p[0]=0
 for i in range(1,n+1):
  v=np.full(n+1,np.inf)
  for j in range(max(1,i-7),min(n,i+7)+1):v[j]=abs(a[i-1]-b[j-1])+min(p[j],v[j-1],p[j-1])
  p=v
 return float(p[n])
historical={y:read_wth_rows([src/f'CNHL{y%100:02d}01.WTH']) for y in range(2004,2014)};features=['rain','tmax','tmin','srad'];scale=np.maximum(np.std([[z[k] for k in features] for w in historical.values() for z in w.values()],axis=0),1e-6);historical={y:w for y,w in historical.items() if y!=2012}
summary=[];statuses=[]
for year in [2014,2015,2016]:
 B=O/str(year);B.mkdir(exist_ok=True)
 if (B/'year_result.json').exists():
  saved=json.loads((B/'year_result.json').read_text());summary+=saved.get('rows',[]);statuses.append(saved['status']);continue
 try:
  control=R/'five_site_masked_r3_forecast/runs_conservative_reduce_20261128/DQN/HL/remaining'/str(year)/'control';logs=json.loads((control/'decisions.json').read_text());assert all(x['applied']%4==0 for x in logs)
  events=[x for x in logs if x['applied']//4>0]
  if not events:raise RuntimeError('No original irrigation event; no eligible first-cycle test')
  first=events[0];t0=date.fromisoformat(first['date']);cut=t0+timedelta(days=13);dose=first['applied']//4*15
  actual=read_wth_rows([src/f'CNHL{year%100:02d}01.WTH']);days=[d for d in actual if date(year,5,1)<=d<=cut];a=np.array([[actual[d][k] for k in features] for d in days])/scale;scores=[]
  for y,w in historical.items():
   z=np.array([[w[date(y,d.month,d.day)][k] for k in features] for d in days])/scale;scores.append(dict(year=y,DTW=sum(dtw(a[:,j],z[:,j]) for j in range(4))))
  analogue=min(scores,key=lambda x:(x['DTW'],x['year']))['year'];dest=B/'forecast_inputs/HL'
  if not dest.exists():shutil.copytree(src,dest)
  output=[]
  for line in (src/f'CNHL{year%100:02d}01.WTH').read_text(encoding='utf-8-sig').splitlines():
   tok=line.split()
   if len(tok)>=5 and tok[0].isdigit() and len(tok[0])==7:
    d=date(year,1,1)+timedelta(days=int(tok[0][-3:])-1)
    if d>cut:
     z=historical[analogue][date(analogue,d.month,d.day)];line=f'{tok[0]} {z["srad"]:5.1f} {z["tmax"]:5.1f} {z["tmin"]:5.1f} {z["rain"]:5.1f}'
   output.append(line)
  wth=dest/f'CNHL{year%100:02d}01.WTH'
  if not (B/'design.json').exists():wth.write_text('\n'.join(output)+'\n',encoding='utf-8')
  merged=read_wth_rows([wth]);assert all(merged[d]==actual[d] for d in actual if d<=cut);assert all(merged[d]==historical[analogue][date(analogue,d.month,d.day)] for d in actual if d>cut)
  design=dict(t0=t0.isoformat(),year=year,forecast_end=cut.isoformat(),analogue_year=analogue,scores=scores,short_days=7,update_days=14,prefix_path=(control/'decisions.json').relative_to(R).as_posix(),forecast_input=dest.parent.relative_to(R).as_posix(),first_original_mm=dose,forecast_hash=hashlib.sha256(wth.read_bytes()).hexdigest(),parameters_changed=False)
  (B/'design.json').write_text(json.dumps(design,indent=2))
  def run(name,weather='forecast',mode=0,horizon=0,first=-1):
   p=B/'branches'/name/'result.json'
   if not p.exists():
    cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-w','/workspaces/gym-dssat-pdi','nifty_taussig','/opt/gym_dssat_pdi/bin/python',entry.relative_to(R).as_posix(),str(year),name,weather,str(mode),str(horizon),str(first)]
    with (B/(name+'.log')).open('a',encoding='utf-8') as f:subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
   v=json.loads(p.read_text());print(year,name,v['status'],v.get('yield_kg_ha'),flush=True);return v
  base=run('baseline','actual');assert base['status']=='ok'
  expected=pd.read_csv(next(control.rglob('validation.csv'))).iloc[0];assert abs(base['yield_kg_ha']-expected.final_grnwt)<1.1 and base['irrigation']==expected.total_irrigation and expected.total_n==0
  outer=[run(f'outer_{m}',mode=m) for m in [0,1,2,3]];valid=[v for v in outer if v['status']=='ok']
  for v in valid:v['pareto']=not any(w['irrigation']<=v['irrigation'] and w['yield_kg_ha']>=v['yield_kg_ha'] and w['WP_ET']>=v['WP_ET'] and (w['irrigation']<v['irrigation'] or w['yield_kg_ha']>v['yield_kg_ha'] or w['WP_ET']>v['WP_ET']) for w in valid)
  front=[v for v in valid if v['pareto'] and v['yield_kg_ha']>0];assert front,'No positive-yield seasonal candidate'
  if len(front)==1:chosen=front[0]
  else:
   x=np.array([[v['yield_kg_ha'],v['WP_ET'],1/(1+v['irrigation'])] for v in front]);p=x/np.maximum(x.sum(axis=0),1e-12);ent=-np.sum(np.where(p>0,p*np.log(np.maximum(p,1e-12)),0),axis=0)/np.log(len(front));weights=(1-ent)/max(sum(1-ent),1e-12);z=x/np.maximum(np.linalg.norm(x,axis=0),1e-12)*weights;plus=np.linalg.norm(z-z.max(axis=0),axis=1);minus=np.linalg.norm(z-z.min(axis=0),axis=1)
   for v,score in zip(front,minus/np.maximum(plus+minus,1e-12)):v['TOPSIS']=float(score)
   chosen=max(front,key=lambda v:(v['TOPSIS'],v['yield_kg_ha'],-v['irrigation']))
  pd.DataFrame(valid).to_csv(B/'outer_candidates.csv',index=False)
  trajectory=json.loads((B/'branches'/chosen['name']/'decisions.json').read_text());remaining=(date.fromisoformat(trajectory[-1]['date'])-t0).days;assert remaining>7,'Predicted endpoint within seven days not supported in this frozen prototype'
  deadline=(t0+timedelta(days=6)).isoformat();target=next(x for x in trajectory if x['date']==deadline)['after']['AW_mm']
  inner=[run(f'inner_{v}',mode=chosen['mode'],horizon=7,first=v) for v in [dose,max(0,dose-15)]];ib=inner[0];assert ib['status']=='ok'
  safe=[v for v in inner if v['status']=='ok' and v['stress_sum']<=ib['stress_sum']+1e-8 and v['end_state']['biomass']>=ib['end_state']['biomass']-1e-8];assert safe
  old=min(safe,key=lambda v:(v['irrigation'],-v['end_state']['biomass']));with_reserve=[v for v in safe if v['end_state']['AW_mm']>=target-1e-5]
  if not with_reserve:raise RuntimeError('No short-term candidate meets upper-plan reserve; do not silently relax')
  reserve=min(with_reserve,key=lambda v:(v['irrigation'],-v['end_state']['biomass']))
  (B/'decision_before_actual.json').write_text(json.dumps(dict(outer=chosen,old_first=old['first'],reserve_first=reserve['first'],predicted_remaining_days=remaining,upper_AW=target,inner=inner,actual_future_yield_used=False),indent=2));rows=[]
  sources=[('baseline','baseline',base)]
  actual_cache={}
  for arm,picked in [('old_proxy',old),('reserve',reserve)]:
   key=picked['first']
   if key not in actual_cache:actual_cache[key]=(f'actual_first_{key}',run(f'actual_first_{key}','actual',chosen['mode'],first=key))
   name,v=actual_cache[key];sources.append((arm,name,v))
  baselog=json.loads((B/'branches/baseline/decisions.json').read_text())
  for arm,name,v in sources:
   assert v['status']=='ok';rec=json.loads((B/'branches'/name/'decisions.json').read_text());assert [x['date'] for x in rec]==[x['date'] for x in baselog]
   y=rec[-1]['after']['grain'];by=baselog[-1]['after']['grain'];rows.append(dict(year=year,arm=arm,t0=t0.isoformat(),analogue_year=analogue,mode=chosen['mode'],yield_kg_ha=y,irrigation_mm=v['irrigation'],nitrogen_kg_ha=v['nitrogen'],yield_delta=y-by,water_delta=v['irrigation']-base['irrigation'],strict_pass=y>=by and v['irrigation']<=base['irrigation'] and v['nitrogen']<=base['nitrogen'],changed_action_days=sum(a['applied']!=b['applied'] for a,b in zip(rec,baselog)),source=name))
  result=dict(status='complete',rows=rows);summary+=rows;statuses.append(dict(year=year,status='complete'))
 except Exception:
  result=dict(status='failed',year=year,error=traceback.format_exc(),rows=[]);statuses.append(dict(year=year,status='failed',error=result['error']));print(result['error'],flush=True)
 (B/'year_result.json').write_text(json.dumps(result,indent=2));pd.DataFrame(summary).to_csv(O/'comparison.csv',index=False);(O/'status.json').write_text(json.dumps(statuses,indent=2))
print(pd.DataFrame(summary).to_string(index=False))
