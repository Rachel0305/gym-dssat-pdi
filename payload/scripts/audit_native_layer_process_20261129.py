from pathlib import Path
import json,hashlib,sys
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'five_site_masked_r3_forecast'))
from layer_water_ledger_20261128 import partition,step
O=R/'results/forecast_native_layer_process_audit_20261129';O.mkdir(exist_ok=True)
B=R/'five_site_masked_r3_forecast/runs_loss2016_probe_20261128/DQN/HL/remaining/2016'
files=[R/'results/dssat_pdi_source_trace_036/final_gate.json',R/'results/dssat_pdi_source_trace_036/binary_source_binding.json',R/'five_site_masked_r3_forecast/layer_water_ledger_20261128.py',R/'training_inputs/weather_ppo/SY/sy_2012_2014_ic_diagnosis_016_01_runs/sy2014_ic1_single/pdi_tmp_snapshot/dssat-pdi.yml']
daily=[];layers=[]
for arm in ['control','conservative']:
 p=B/arm/'decisions.json';files.append(p);data=json.loads(p.read_text())
 for x,y in zip(data,data[1:]):
  z=x['raw_state'];n=y['raw_state'];th=np.asarray(z['dlayr'],float).ravel()*10;ll=np.asarray(z['ll'],float).ravel();dul=np.asarray(z['dul'],float).ravel();before=np.asarray(z['sw'],float).ravel()*th;actual=np.asarray(n['sw'],float).ravel()*th
  root=float(z['rtdep'])*10;fraction=np.minimum(th,np.maximum(0,root-np.r_[0,np.cumsum(th[:-1])]))/th
  rain=x['rain'][0];irr=x['applied']//4*15;runoff=float(n['runoff']);et=float(n['ep'])+float(n['es']);inflow=rain+irr-runoff
  assert inflow>=-1e-5
  pred,res=step(before,th,ll,dul,fraction,max(0,inflow),et)
  actualAW=partition(actual,th,ll,dul,fraction)['AW'];predAW=partition(pred,th,ll,dul,fraction)['AW']
  daily.append(dict(arm=arm,date=x['date'],oracle=True,rain=rain,irrigation=irr,runoff=runoff,ET_proxy=et,net_input=inflow,actual_total_change=float(sum(actual-before)),predicted_total_change=float(sum(pred-before)),total_error=float(sum(pred-actual)),layer_MAE=float(np.mean(np.abs(pred-actual))),layer_max_abs_error=float(np.max(np.abs(pred-actual))),AW_error=predAW-actualAW,dry=rain==0 and irr==0))
  if x['date']=='2016-06-30' or (rain==0 and irr==0 and '2016-06-27'<=x['date']<='2016-07-04'):
   for j in range(len(th)):
    layers.append(dict(arm=arm,date=x['date'],layer=j+1,bottom_cm=sum(th[:j+1])/10,before_water=before[j],actual_water=actual[j],oracle_predicted_water=pred[j],actual_change=actual[j]-before[j],predicted_change=pred[j]-before[j],error=pred[j]-actual[j]))
d=pd.DataFrame(daily);d.to_csv(O/'oracle_flow_daily.csv',index=False);pd.DataFrame(layers).to_csv(O/'oracle_layer_comparison.csv',index=False)
summ=[]
for arm,g in d.groupby('arm'):
 for name,h in [('all',g),('dry',g[g.dry]),('event',g[g.date=='2016-06-30'])]:
  summ.append(dict(arm=arm,subset=name,n=len(h),max_abs_total_error=h.total_error.abs().max(),mean_layer_MAE=h.layer_MAE.mean(),max_layer_error=h.layer_max_abs_error.max(),AW_MAE=h.AW_error.abs().mean()))
pd.DataFrame(summ).to_csv(O/'oracle_summary.csv',index=False)
manifest=[dict(path=str(p.relative_to(R)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]
(O/'input_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
historical=json.loads(files[0].read_text())
status=dict(source_status='MATCHED_WATER_PROCESS_SOURCE_NOT_AVAILABLE_IN_PROJECT',historical_source_status=historical['native_pdi_source_status'],historical_trace_not_current_binary_verification=True,online_rule_changed=False,new_simulations=0,oracle_results_are_not_forecasts=True,decision='Do not connect simplified layer model to irrigation decisions; matching source and layer flux definitions remain necessary')
(O/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
print(pd.DataFrame(summ).to_string(index=False));print(d[d.date=='2016-06-30'].to_string(index=False))
