from pathlib import Path
import json,csv,subprocess
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1];O=R/'results/forecast_loss2016_audit_20261128';O.mkdir(exist_ok=True)
B=R/'five_site_masked_r3_forecast/runs_loss2016_probe_20261128/DQN/HL/remaining/2016'
old=R/'five_site_masked_r3_forecast/runs_conservative_reduce_20261128/DQN/HL/remaining/2016'
frames={};repeats=[];daily={}
for arm in ['control','conservative']:
 d=B/arm
 if not (d/'replay.ok').exists():
  cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-w','/workspaces/gym-dssat-pdi','nifty_taussig','/opt/gym_dssat_pdi/bin/python','five_site_masked_r3_forecast/local_loss2016_probe_20261128.py',arm,'HL','DQN','2016']
  with (O/(arm+'.log')).open('w',encoding='utf-8') as f:subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
 def validation(root):return list(csv.DictReader(next(root.rglob('validation.csv')).open(encoding='utf-8-sig')))[0]
 v=validation(d);v0=validation(old/arm);rec=json.loads((d/'decisions.json').read_text());rec0=json.loads((old/arm/'decisions.json').read_text())
 assert [(x['date'],x['policy'],x['applied']) for x in rec]==[(x['date'],x['policy'],x['applied']) for x in rec0]
 repeats.append(dict(arm=arm,original_yield=float(v0['final_grnwt']),repeat_yield=float(v['final_grnwt']),repeat_difference=float(v['final_grnwt'])-float(v0['final_grnwt']),actions_identical=True))
 rows=[]
 for x in rec:
  row={k:x[k] for k in ['date','policy','applied','stress','AW_mm','TAW_mm']};z=x['raw_state']
  row.update({k:float(z[k]) for k in ['rtdep','eo','eop','eos','ep','es','runoff','rain','istage','vstage','grnwt','topwt','xlai','dap'] if k in z});row['profile_water']=float(np.dot(np.asarray(z['sw']).ravel(),np.asarray(z['dlayr']).ravel()*10));rows.append(row)
 frames[arm]=pd.DataFrame(rows).set_index('date')
 daily[arm]=pd.read_csv(next(d.rglob('*_daily.csv'))).set_index('date')
 print(repeats[-1],flush=True)
c=frames['control'];t=frames['conservative'];assert c.index.equals(t.index)
m=c.add_suffix('_control').join(t.add_suffix('_rule'));changes=[]
for k in ['AW_mm','profile_water','stress','grnwt','topwt','xlai','ep','es','eo']:
 if k not in c:continue
 delta=t[k]-c[k];m[k+'_delta']=delta;nonzero=delta[delta.abs()>1e-7]
 changes.append(dict(field=k,first_difference_date=str(nonzero.index[0]) if len(nonzero) else None,first_difference=float(nonzero.iloc[0]) if len(nonzero) else 0,max_abs_difference=float(delta.abs().max()),peak_date=str(delta.abs().idxmax()),peak_signed_difference=float(delta.loc[delta.abs().idxmax()]),last_difference=float(delta.iloc[-1])))
m.to_csv(O/'paired_daily_state.csv');pd.DataFrame(changes).to_csv(O/'difference_onsets.csv',index=False)
dc=daily['control'];dt=daily['conservative'];dm=dc[['grnwt','topwt','xlai','swfac']].join(dt[['grnwt','topwt','xlai','swfac']],rsuffix='_rule')
for k in ['grnwt','topwt','xlai','swfac']:dm[k+'_delta']=dm[k+'_rule']-dm[k]
dm.to_csv(O/'paired_evaluator_daily.csv')
audit=dict(repetitions=repeats,rule_yield_delta=repeats[1]['repeat_yield']-repeats[0]['repeat_yield'],changes=changes,strict_pass=repeats[1]['repeat_yield']>=repeats[0]['repeat_yield'])
(O/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');print(json.dumps(audit,indent=2))
