from pathlib import Path
import subprocess,json,csv
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'results/forecast_event_mechanism_audit_20261128';O.mkdir(exist_ok=True)
B=R/'five_site_masked_r3_forecast/runs_event_probe_20261128/DQN/HL/smoke'
expected={x['arm']:x for x in json.loads((R/'results/forecast_fixed_event_diagnostic_20261128/comparison.json').read_text())}
frames=[]
for arm in ['control','reduce0','reduce1','reduce2']:
 d=B/arm
 if not (d/'replay.ok').exists():
  cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-w','/workspaces/gym-dssat-pdi','nifty_taussig','/opt/gym_dssat_pdi/bin/python','five_site_masked_r3_forecast/local_event_probe_20261128.py',arm,'HL','DQN','2023']
  with (O/(arm+'.log')).open('w',encoding='utf-8') as f:subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
 v=list(csv.DictReader(next(d.rglob('validation.csv')).open(encoding='utf-8-sig')))[0]
 assert abs(float(v['final_grnwt'])-expected[arm]['yield_kg_ha'])<1e-5
 for x in json.loads((d/'decisions.json').read_text()):
  z=x['raw_state'];sw,ll,dul,depth=[np.asarray(z[k],float).ravel() for k in ['sw','ll','dul','dlayr']]
  root=float(z['rtdep']);w=np.minimum(depth,np.maximum(0,root-np.r_[0,np.cumsum(depth[:-1])]))*10
  row=dict(arm=arm,date=x['date'],irrigation=x['applied']//4*15,policy_irrigation=x['policy']//4*15,stress=x['stress'],AW=float(np.dot(np.clip(sw-ll,0,dul-ll),w)),TAW=float(np.dot(dul-ll,w)),profile_water=float(np.dot(sw,depth*10)))
  row.update({k:float(z[k]) for k in ['rtdep','eo','eop','eos','ep','es','runoff','rain','istage','vstage','grnwt','topwt','dap']});frames.append(row)
 print(arm,'verified',flush=True)
df=pd.DataFrame(frames);df.to_csv(O/'daily_state_all.csv',index=False)
control=df[df.arm=='control'].set_index('date');windows=[];summary=[]
for arm,event in zip(['reduce0','reduce1','reduce2'],['2023-06-17','2023-06-24','2023-08-06']):
 g=df[df.arm==arm].set_index('date');merged=g.join(control,rsuffix='_control');merged['offset']=(pd.to_datetime(merged.index)-pd.Timestamp(event)).days
 for k in ['AW','profile_water','stress','ep','es','grnwt','topwt']:merged[k+'_delta']=merged[k]-merged[k+'_control']
 assert (merged.loc[merged.offset<=0,'AW_delta'].abs()<1e-5).all()
 window=merged[merged.offset.between(-3,14)].copy();window['event']=event;windows.append(window.reset_index())
 post=merged[merged.offset>0];week=merged[merged.offset.between(1,7)];e=control.loc[event]
 summary.append(dict(arm=arm,event=event,yield_delta=expected[arm]['yield_delta'],AW_before=e.AW,TAW_before=e.TAW,stress_before=e.stress,stage=e.istage,potential_ET_before=e.eo,actual_ET_proxy_before=e.ep+e.es,min_AW_delta_next7=week.AW_delta.min(),max_stress_increase_rest=post.stress_delta.max(),stress_days_rest_control=int((post.stress_control>.05).sum()),stress_days_rest_variant=int((post.stress>.05).sum()),actual_ET_proxy_delta_rest=float((post.ep_delta+post.es_delta).sum()),policy_irrigation_difference_days=int((post.policy_irrigation!=post.policy_irrigation_control).sum())))
pd.concat(windows).to_csv(O/'event_windows.csv',index=False);s=pd.DataFrame(summary);s.to_csv(O/'event_summary.csv',index=False)
print(s.to_string(index=False))
