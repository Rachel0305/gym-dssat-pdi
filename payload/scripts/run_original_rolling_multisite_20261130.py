import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import sys,time,gc,traceback,shutil,subprocess
from pathlib import Path
from datetime import date,timedelta
import pandas as pd
from original_rolling_multisite_engine_20261130 import MultiNative,R,O,get,put,sha
METRICS=['yield_kg_ha','irrigation','nitrogen','ETCP','WP_ET','PFP_N','score','irrigation_events','nitrogen_events']
def memory_guard():
 while True:
  mem=dict(x.split(':',1) for x in Path('/proc/meminfo').read_text().splitlines())
  low_mem=int(mem['MemAvailable'].split()[0])<2097152;low_disk=shutil.disk_usage(R).free<15*2**30
  if not low_mem and not low_disk:return
  put(O/'resource_pause.json',dict(low_memory=low_mem,low_disk=low_disk,time=time.time()));print('RESOURCE PAUSE',low_mem,low_disk,flush=True);time.sleep(30)
def gate(v,b):return v['yield_kg_ha']>=b['yield_kg_ha']-1e-7 and v['irrigation']<=b['irrigation'] and v['nitrogen']<=b['nitrogen']
def choose_day(e,prefix,committed,today,idx,mode,plan):
 expected=committed[-1]['after'] if committed else None
 if idx%14==0:
  root,wm=e.forecast(today,14);options=[e.rollout(f'p{idx:03d}_m{m}',root,prefix,today,mode=m,expected=expected) for m in [0,1,2,3]];assert all(v['status']=='ok' for v in options)
  base=options[0];v=min([x for x in options if gate(x,base)],key=lambda x:(x['irrigation'],-x['yield_kg_ha'],x['mode']));mode=v['mode'];plan=dict(date=str(today),mode=mode,weather=wm,predictions=[{k:x[k] for k in ['mode','yield_kg_ha','irrigation','nitrogen']} for x in options]);put(e.out/'plans'/f'{today:%Y%m%d}.json',plan)
 root,wm=e.forecast(today,7);base=e.rollout(f'd{idx:03d}_auto',root,prefix,today,mode=mode,days=7,expected=expected);assert base['status']=='ok';options=[base]
 if base['irrigation_window']>0:
  for dose in base['first_step']['legal_doses']:
   if dose==base['first_step']['applied']//4*15:continue
   v=e.rollout(f'd{idx:03d}_i{dose}',root,prefix,today,mode=mode,days=7,first=dose,expected=expected)
   if v['status']=='ok':options.append(v)
 feasible=[x for x in options if x['stress_sum']<=base['stress_sum']+1e-8 and x['end_state']['biomass']>=base['end_state']['biomass']-1e-8 and x['end_state']['AW']>=base['end_state']['AW']-1e-5 and x['irrigation_window']<=base['irrigation_window']]
 v=min(feasible,key=lambda x:(x['irrigation_window'],-x['end_state']['biomass'],x['first_step']['applied']))
 return dict(date=str(today),mode=mode,plan=plan,weather=wm,selected=v['name'],committed=v['first_step'],options=[dict(name=x['name'],I=x['first_step']['applied']//4*15,N=x['first_step']['applied']%4*40,water7=x['irrigation_window'],stress7=x['stress_sum'],AW7=x['end_state']['AW'],biomass7=x['end_state']['biomass']) for x in options])
def baseline(e):
 b=e.rollout('original',e.actual_root,{},date(e.year,1,1));assert b['status']=='ok';records=get(R/b['records_path']);e.start=date.fromisoformat(records[0]['date']);return b,records
def smoke():
 assert not (O/'smoke_pass.json').exists();rows=[]
 for row in pd.read_csv(O/'frozen_models.csv').itertuples():
  memory_guard();e=MultiNative(row.site,row.method,2023,O/'cases'/row.site/row.method/'2023');b,records=baseline(e)
  old=pd.read_csv(R/str(row.source).replace('\\','/'));assert abs(b['yield_kg_ha']-float(old.grain_yield_kg_ha.iloc[-1]))<=1.1;assert b['irrigation']==old.irrigation_executed_mm.sum();assert b['nitrogen']==old.nitrogen_executed_kg_ha.sum()
  short=e.rollout('interface_7day',e.actual_root,{},e.start,days=7);assert short['status']=='ok';assert short['first_step']['applied']==records[0]['applied'] and e.same(short['first_step']['after'],records[0]['after'])
  rows.append(dict(site=row.site,method=row.method,baseline_yield=b['yield_kg_ha'],I=b['irrigation'],N=b['nitrogen'],status='PASS'));pd.DataFrame(rows).to_csv(O/'interface_smoke.csv',index=False);print('INTERFACE PASS',row.site,row.method,flush=True);del e;gc.collect()
 # Recompute 14 closed-loop days on the exact successful HL2015 trajectory.
 e=MultiNative('HL','DQN',2015,O/'smoke_hl2015');b,orig=baseline(e);prefix={};committed=[];mode=0;plan=None;oldroot=R/'results/full_season_rolling_7_14_20261129/2015/perfect_7_14'
 for idx in range(14):
  today=e.start+timedelta(days=idx);v=choose_day(e,prefix,committed,today,idx,mode,plan);old=get(oldroot/'days'/f'{today:%Y%m%d}.json');rec=v['committed'];assert rec['applied']==old['committed']['applied'] and e.same(rec['after'],old['committed']['after']);prefix[str(today)]=rec['applied'];committed.append(rec);mode=v['mode'];plan=v['plan'];put(e.out/'days'/f'{today:%Y%m%d}.json',v)
 # All legacy candidates must have N=0 for exact mathematical equivalence.
 zero=True
 for fp in (oldroot/'branches').glob('*/decisions.json'):
  if any(x['proposal']%4!=0 for x in get(fp)):zero=False;break
 legacy=get(oldroot/'branches/actual_verification/result.json');assert abs(legacy['yield_kg_ha']-4849.2889404296875)<1e-7 and legacy['irrigation']==105 and legacy['nitrogen']==0
 if not zero:
  put(O/'legacy_cache_gate.json',dict(status='NO_REUSE',reason='nonzero nitrogen proposal in legacy forecast'));raise RuntimeError('Legacy equivalence requires full rerun; investigate before formal queue')
 full=get(oldroot/'branches/actual_verification/decisions.json');ap={x['date']:x['applied'] for x in full};actual=e.rollout('legacy_actual_verification',e.actual_root,ap,date.fromisoformat(full[-1]['date'])+timedelta(days=1));ar=get(R/actual['records_path']);assert actual['yield_kg_ha']==legacy['yield_kg_ha'];assert all(a['applied']==b['applied'] and e.same(a['after'],b['after']) for a,b in zip(ar,full))
 put(O/'smoke_pass.json',dict(status='PASS',interfaces=20,HL2015_recomputed_closed_loop_days=14,legacy_forecast_nitrogen_all_zero=True,HL2015_actual_yield=actual['yield_kg_ha'],HL2015_actual_I=actual['irrigation'],full_actual_verification=True));print('ALL SMOKE PASS',flush=True)
def run_pair(site,method,year):
 memory_guard();root=O/'cases'/site/method/str(year)
 if (root/'complete.json').exists():return
 if site=='FQ':assert get(O/'diagnostics/FQ_cold_fixed_smoke/smoke_pass.json')['status']=='PASS'
 e=MultiNative(site,method,year,root);b,orig=baseline(e)
 # Reuse only an equivalent legacy full rolling experiment, never just a matching year.
 legacyroot=R/f'results/full_season_rolling_7_14_20261129/{year}/perfect_7_14'
 if site=='HL' and method=='DQN' and year in [2014,2015,2016,2023] and get(O/'smoke_pass.json')['status']=='PASS':
  zero=all(all(x['proposal']%4==0 for x in get(fp)) for fp in (legacyroot/'branches').glob('*/decisions.json'))
  if zero:
   a=get(legacyroot/'branches/actual_verification/result.json');records=get(legacyroot/'branches/actual_verification/decisions.json');assert get(legacyroot/'verification.json')['status']=='PASS'
   for fp in (legacyroot/'days').glob('*.json'):
    day=get(fp);current=day['committed'];assert current['proposal']%4==0
   a['nitrogen_events']=0;put(root/'reuse.json',dict(source=str(legacyroot.relative_to(R)),model_sha256=e.identity['model_sha256'],input_sha256=e.identity['actual_weather_sha256'],legacy_all_proposals_N_zero=True,rule_equivalence_smoke=str((O/'smoke_pass.json').relative_to(R))))
   save_complete(e,b,a,True);return
 prefix={};committed=[];mode=0;plan=None;today=e.start;idx=0
 while True:
  memory_guard();fp=root/'days'/f'{today:%Y%m%d}.json'
  v=get(fp) if fp.exists() else choose_day(e,prefix,committed,today,idx,mode,plan)
  rec=v['committed'];mode=v['mode'];plan=v['plan'];assert rec['date']==str(today);put(fp,v)
  if idx==0 or (rec['applied']!=rec['proposal'] and not (root/'changed_first_step_pass.json').exists()):
   a=e.rollout(f'actual_step_{idx:03d}',e.actual_root,prefix,today,days=1,first=rec['applied']//4*15,expected=committed[-1]['after'] if committed else None);assert a['status']=='ok' and a['first_step']['applied']==rec['applied'] and e.same(a['first_step']['after'],rec['after']);put(root/('first_step_pass.json' if idx==0 else 'changed_first_step_pass.json'),dict(status='PASS',date=str(today)))
  prefix[str(today)]=rec['applied'];committed.append(rec);put(O/'progress.json',dict(site=site,method=method,year=year,date=str(today),days=len(committed),I=sum(x//4*15 for x in prefix.values()),N=sum(x%4*40 for x in prefix.values()),simulations=e.simulations,time=time.time()))
  if idx%14==0:print('DAY',site,method,year,today,len(committed),flush=True)
  if rec['done']:break
  today+=timedelta(days=1);idx+=1;assert idx<250
 a=e.rollout('actual_verification',e.actual_root,prefix,today+timedelta(days=1));assert a['status']=='ok';ar=get(R/a['records_path']);assert len(ar)==len(committed);assert all(x['applied']==y['applied'] and e.same(x['before'],y['before']) and e.same(x['after'],y['after']) for x,y in zip(ar,committed));put(root/'verification.json',dict(status='PASS',days=len(ar),all_committed_states_match_actual=True));save_complete(e,b,a,False)
def save_complete(e,b,a,reused):
 row=dict(site=e.site,method=e.method,year=e.year,seed=e.seed,step=e.step,reused=reused,status='PASS',reset_protocol=e.identity.get('reset_protocol','legacy_reset_full_trajectory_verified'))
 for k in METRICS:row['original_'+k]=b.get(k);row['assisted_'+k]=a.get(k)
 row.update(yield_delta=a['yield_kg_ha']-b['yield_kg_ha'],yield_change_pct=100*(a['yield_kg_ha']/b['yield_kg_ha']-1) if b['yield_kg_ha']>0 else None,water_delta=a['irrigation']-b['irrigation'],nitrogen_delta=a['nitrogen']-b['nitrogen'],joint_pass=gate(a,b));put(e.out/'complete.json',row);print('PAIR COMPLETE',e.site,e.method,e.year,row['yield_delta'],row['water_delta'],row['nitrogen_delta'],flush=True)
def prepare():
 O.mkdir(exist_ok=True);p=R/'results/selected_20261128_delivery_index_20261129/case_forecast_20_representatives.csv';d=pd.read_csv(p);assert len(d)==20 and not d.duplicated(['site','method']).any();d['model']=d.model.str.replace('\\','/',regex=False);d['model_sha256']=[sha(R/x) for x in d.model];d.to_csv(O/'frozen_models.csv',index=False);put(O/'protocol_identity.json',dict(prompt_sha256=sha(R/'prompts/20261130_original_7_14_all_sites_models_10years.md'),manifest_source_sha256=sha(p),years=list(range(2014,2024)),cases=200,policy='original_2015_successful_rolling',new_budget=False,model_N_preserved=True))
def queue():
 assert get(O/'smoke_pass.json')['status']=='PASS';models=pd.read_csv(O/'frozen_models.csv');tasks=[(s,m,y) for s in ['HL','FQ','LC','SY','YC'] for m in ['DQN','PPO','R3','A2C'] for y in range(2014,2024)];assert len(tasks)==200
 tasks.sort(key=lambda x:(x[2]!=2023,['HL','FQ','LC','SY','YC'].index(x[0]),['DQN','PPO','R3','A2C'].index(x[1]),x[2]))
 assert len(set(tasks))==200 and all(y==2023 for _,_,y in tasks[:20])
 put(O/'queue_order.json',dict(priority_year=2023,tasks=[dict(site=s,method=m,year=y) for s,m,y in tasks]))
 put(O/'queue_process.json',dict(pid=os.getpid(),started_at=time.time(),command='--queue'))
 for site,method,year in tasks:
  if year!=2023:
   priority_done=len(list((O/'cases').glob('*/*/2023/complete.json')))
   if priority_done<20:
    total_done=len(list((O/'cases').glob('*/*/*/complete.json')))
    put(O/'queue_status.json',dict(status='paused_priority_technical_failures',completed=total_done,total=200,priority_year=2023,priority_completed=priority_done,priority_total=20,time=time.time()))
    print('PRIORITY INCOMPLETE: technical failures retained; not starting lower-priority years',flush=True);return
  fp=O/'cases'/site/method/str(year)/'complete.json'
  if not fp.exists():
   log=O/'logs'/f'{site}_{method}_{year}.log';log.parent.mkdir(exist_ok=True)
   started=time.monotonic()
   with log.open('a',encoding='utf-8') as f:r=subprocess.run([sys.executable,'-u',str(Path(__file__)),'--pair',site,method,str(year)],cwd=R,stdout=f,stderr=subprocess.STDOUT)
   put(O/'cases'/site/method/str(year)/'runtime.json',dict(wall_seconds=time.monotonic()-started,exit_code=r.returncode))
   if r.returncode:
    error=dict(site=site,method=method,year=year,exit_code=r.returncode,log=str(log.relative_to(R)),time=time.time(),status='technical_incomplete')
    put(O/'error_history'/f'{int(time.time())}_{site}_{method}_{year}.json',error)
    if year==2023:
     put(O/'cases'/site/method/str(year)/'blocked.json',error)
     total_done=len(list((O/'cases').glob('*/*/*/complete.json')));priority_done=len(list((O/'cases').glob('*/*/2023/complete.json')))
     put(O/'queue_status.json',dict(status='running_with_technical_incomplete',completed=total_done,total=200,priority_year=2023,priority_completed=priority_done,priority_total=20,time=time.time()))
     print('TECHNICAL INCOMPLETE; continuing other 2023 combinations',site,method,flush=True)
     subprocess.run([sys.executable,str(R/'scripts/summarize_original_rolling_20261130.py')],cwd=R);continue
    put(O/'queue_failure.json',error);raise RuntimeError('pair worker failed; see queue_failure.json')
  complete=[get(p) for p in (O/'cases').glob('*/*/*/complete.json')];pd.DataFrame(complete).to_csv(O/'paired_results.csv',index=False);priority_done=sum(x['year']==2023 for x in complete);put(O/'queue_status.json',dict(status='running' if len(complete)<200 else 'complete',completed=len(complete),total=200,priority_year=2023,priority_completed=priority_done,priority_total=20,time=time.time()));print('QUEUE',len(complete),'/200',site,method,year,'2023',priority_done,'/20',flush=True)
  r=subprocess.run([sys.executable,str(R/'scripts/summarize_original_rolling_20261130.py')],cwd=R)
  assert r.returncode==0,'summary failed'
  if year==2023:
   r=subprocess.run([sys.executable,str(R/'scripts/plot_original_rolling_2023_20261130.py')],cwd=R)
   assert r.returncode==0,'2023 daily plotting failed'
if __name__=='__main__':
 try:
  if '--prepare' in sys.argv:prepare()
  elif '--smoke' in sys.argv:smoke()
  elif '--pair' in sys.argv:run_pair(sys.argv[-3],sys.argv[-2],int(sys.argv[-1]))
  elif '--queue' in sys.argv:queue()
 except Exception:put(O/'failure_last.json',dict(args=sys.argv,error=traceback.format_exc(),time=time.time()));raise
