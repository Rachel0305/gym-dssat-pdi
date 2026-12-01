from pathlib import Path
import json
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'results/forecast_layer_water_balance_20261128/attempt2';O.mkdir(exist_ok=True)
B=R/'five_site_masked_r3_forecast/runs_loss2016_probe_20261128/DQN/HL/remaining/2016'
daily=[];layers=[];inputs=[];events={}
for arm in ['control','conservative']:
 p=B/arm/'decisions.json';inputs.append(str(p.relative_to(R)));data=json.loads(p.read_text())
 for x,y in zip(data,data[1:]):
  assert (pd.Timestamp(y['date'])-pd.Timestamp(x['date'])).days==1
  z=x['raw_state'];n=y['raw_state'];depth=np.asarray(z['dlayr'],float).ravel();before=np.asarray(z['sw'],float).ravel();after=np.asarray(n['sw'],float).ravel();ll=np.asarray(z['ll'],float).ravel();dul=np.asarray(z['dul'],float).ravel()
  assert np.array_equal(depth,np.asarray(n['dlayr']).ravel())
  assert abs(x['rain'][0]-float(n['rain']))<1e-4
  root=float(z['rtdep']);weights=np.minimum(depth,np.maximum(0,root-np.r_[0,np.cumsum(depth[:-1])]))*10
  P=x['rain'][0];I=x['applied']//4*15;runoff=float(n['runoff']);ET=float(n['ep'])+float(n['es']);change=float(np.dot(after-before,depth*10));res=P+I-runoff-ET-change
  row=dict(arm=arm,date=x['date'],next_state_date=y['date'],root_cm=root,rain_mm=P,irrigation_mm=I,runoff_field_mm=runoff,ET_proxy_mm=ET,profile_water_before=float(np.dot(before,depth*10)),profile_water_after=float(np.dot(after,depth*10)),profile_change=change,unclosed_net_outflow=res,root_total_water_change_fixed=float(np.dot(after-before,weights)),root_AW_change_fixed=float(np.dot(np.clip(after-ll,0,dul-ll)-np.clip(before-ll,0,dul-ll),weights)))
  daily.append(row)
  if '2016-06-27'<=x['date']<='2016-07-07':
   for i in range(len(depth)):
    layers.append(dict(arm=arm,date=x['date'],layer=i+1,bottom_cm=float(sum(depth[:i+1])),thickness_cm=depth[i],root_overlap_mm=weights[i],water_before_mm=before[i]*depth[i]*10,water_after_mm=after[i]*depth[i]*10,water_change_mm=(after[i]-before[i])*depth[i]*10,root_total_water_after=after[i]*weights[i],root_AW_after=float(np.clip(after[i]-ll[i],0,dul[i]-ll[i])*weights[i])))
  if x['date']=='2016-06-30':events[arm]=row
df=pd.DataFrame(daily);lf=pd.DataFrame(layers);df.to_csv(O/'daily_profile_balance.csv',index=False);lf.to_csv(O/'event_layer_states.csv',index=False)
df[df.date.between('2016-06-27','2016-07-07')].to_csv(O/'event_profile_window.csv',index=False)
c=lf[(lf.arm=='control')&(lf.date=='2016-06-30')].set_index('layer');t=lf[(lf.arm=='conservative')&(lf.date=='2016-06-30')].set_index('layer');pair=c[['bottom_cm','thickness_cm','root_overlap_mm']].copy()
for k in ['water_before_mm','water_after_mm','water_change_mm','root_total_water_after','root_AW_after']:pair[k+'_rule_minus_control']=t[k]-c[k]
pair.to_csv(O/'event_layer_pair_difference.csv')
assert abs(pair.water_before_mm_rule_minus_control.sum())<1e-8
assert abs(pair.water_after_mm_rule_minus_control.sum()+15)<.001
stats=[]
for arm,g in df.groupby('arm'):
 stats.append(dict(arm=arm,n=len(g),rain_total=g.rain_mm.sum(),irrigation_total=g.irrigation_mm.sum(),runoff_field_total=g.runoff_field_mm.sum(),ET_proxy_total=g.ET_proxy_mm.sum(),net_profile_change=g.profile_change.sum(),unclosed_total=g.unclosed_net_outflow.sum(),max_abs_daily_unclosed=g.unclosed_net_outflow.abs().max(),daily_abs_unclosed_over_01mm=int((g.unclosed_net_outflow.abs()>.1).sum())))
audit=dict(no_new_simulation=True,inputs=inputs,scope='2016 recorded action-state interval; not necessarily whole DSSAT season',events=events,profile_difference_rule_minus_control=float(pair.water_after_mm_rule_minus_control.sum()),fixed_root_total_difference=float(pair.root_total_water_after_rule_minus_control.sum()),fixed_root_AW_difference=float(pair.root_AW_after_rule_minus_control.sum()),statistics=stats)
encoded=json.dumps(audit,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x))
(O/'audit.json').write_text(encoded,encoding='utf-8');print(encoded);print(pair.to_string())
