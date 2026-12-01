from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'five_site_masked_r3_forecast'))
from layer_water_ledger_20261128 import partition,step
O=R/'results/forecast_layer_ledger_validation_20261128';O.mkdir(exist_ok=True)
B=R/'five_site_masked_r3_forecast/runs_loss2016_probe_20261128/DQN/HL/remaining/2016'
rows=[];partitions=[];max_residual=0.
for arm in ['control','conservative']:
 data=json.loads((B/arm/'decisions.json').read_text())
 for i,x in enumerate(data):
  z=x['raw_state'];th=np.asarray(z['dlayr'],float).ravel()*10;ll=np.asarray(z['ll'],float).ravel();dul=np.asarray(z['dul'],float).ravel();root=float(z['rtdep'])*10
  fraction=np.minimum(th,np.maximum(0,root-np.r_[0,np.cumsum(th[:-1])]))/th
  storage=np.asarray(z['sw'],float).ravel()*th;p=partition(storage,th,ll,dul,fraction)
  assert abs(p['AW']-x['AW_mm'])<1e-5
  partitions.append(dict(arm=arm,date=x['date'],**p));pred=[];s=storage.copy();old=min(x['TAW_mm'],x['AW_mm']+x['applied']//4*15);oldtrace=[]
  for day,rain in enumerate(x['rain']):
   # Both candidates retain their original remaining-capacity rain cap.
   er=min(.5*rain,15.,max(0,x['TAW_mm']-old));old=max(0,min(x['TAW_mm'],old+er)-x['demand_proxy']);oldtrace.append(old)
   pp=partition(s,th,ll,dul,fraction);er2=min(.5*rain,15.,max(0,x['TAW_mm']-pp['AW']))
   s,res=step(s,th,ll,dul,fraction,er2+(x['applied']//4*15 if day==0 else 0),x['demand_proxy']);max_residual=max(max_residual,abs(res));pred.append(partition(s,th,ll,dul,fraction)['AW'])
  for h in [1,2,7]:
   if i+h>=len(data):continue
   w=data[i:i+h+1];consecutive=all((pd.Timestamp(b['date'])-pd.Timestamp(a['date'])).days==1 for a,b in zip(w,w[1:]));later=any(t['applied']//4>0 for t in data[i+1:i+h])
   actual=np.asarray(data[i+h]['raw_state']['sw'],float).ravel()*th;actualAW=partition(actual,th,ll,dul,fraction)['AW']
   rows.append(dict(arm=arm,date=x['date'],horizon=h,edited=x['applied']!=x['policy'],eligible=consecutive and not later,stable_root=max(t['TAW_mm'] for t in w)-min(t['TAW_mm'] for t in w)<=.1,actual_AW=actualAW,old_prediction=oldtrace[h-1],layer_prediction=pred[h-1],old_error=oldtrace[h-1]-actualAW,layer_error=pred[h-1]-actualAW))
d=pd.DataFrame(rows);d.to_csv(O/'prediction_windows.csv',index=False);pd.DataFrame(partitions).to_csv(O/'observed_storage_partition.csv',index=False)
summary=[]
for subset in ['all_eligible','stable_root']:
 v=d[d.eligible & (d.stable_root if subset=='stable_root' else True)]
 for h,g in v.groupby('horizon'):
  summary.append(dict(subset=subset,horizon=int(h),n=len(g),old_MAE=g.old_error.abs().mean(),layer_MAE=g.layer_error.abs().mean(),old_bias=g.old_error.mean(),layer_bias=g.layer_error.mean(),layer_max_overestimate=max(0,g.layer_error.max())))
s=pd.DataFrame(summary);s.to_csv(O/'error_comparison.csv',index=False)
passed=bool((s.layer_MAE<s.old_MAE).all())
audit=dict(mass_balance_max_abs_residual=max_residual,partition_verified=True,no_future_state_in_prediction=True,new_simulations=0,forecast_gate_pass=passed,online_rule_modified=False,scope='2016 only; paired trajectories not independent',assumptions='unvalidated layer routing, no explicit drainage or saturation cap')
(O/'gate_status.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');print(s.to_string(index=False));print(audit)
print(d[(d.arm=='conservative')&(d.date=='2016-06-30')].to_string(index=False))
