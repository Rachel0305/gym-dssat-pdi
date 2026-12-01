from pathlib import Path
import json
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1];O=R/'results/forecast_water_prediction_audit_20261128';O.mkdir(exist_ok=True)
B=R/'five_site_masked_r3_forecast/runs_conservative_reduce_20261128/DQN/HL'
rows=[];sources=[];triggers=[];lag=[]
for year in [2023,2014,2015,2016]:
 for arm in ['control','conservative']:
  p=B/('smoke' if year==2023 else 'remaining')/str(year)/arm/'decisions.json'
  data=json.loads(p.read_text());sources.append(str(p.relative_to(R)))
  dates=pd.to_datetime([x['date'] for x in data]);assert dates.is_unique
  for i,x in enumerate(data):
   dose=x['applied']//4*15;taw=x['TAW_mm'];water=min(taw,x['AW_mm']+dose);trace=[];eff=[]
   for rain in x['rain']:
    er=min(.5*rain,15.,max(0,taw-water));eff.append(er);water=max(0,min(taw,water+er)-x['demand_proxy']);trace.append(water)
   edited=x['applied']!=x['policy']
   if edited:assert np.allclose(trace,x['trace'],rtol=0,atol=1e-9)
   for h in [1,2,7]:
    if i+h>=len(data):continue
    win=data[i:i+h+1];consecutive=all((dates[j+1]-dates[j]).days==1 for j in range(i,i+h));capacity_change=max(z['TAW_mm'] for z in win)-min(z['TAW_mm'] for z in win)
    later=any(z['applied']//4>0 for z in data[i+1:i+h]);valid=consecutive and capacity_change<=.1 and not later
    row=dict(year=year,arm=arm,date=x['date'],horizon=h,edited=edited,irrigation_mm=dose,predicted_AW=trace[h-1],actual_AW=data[i+h]['AW_mm'],error=trace[h-1]-data[i+h]['AW_mm'],rain_sum=sum(x['rain'][:h]),effective_rain_proxy=sum(eff[:h]),demand_proxy_total=h*x['demand_proxy'],capacity_change=capacity_change,later_irrigation=later,consecutive=consecutive,eligible=valid,floor=x['floor_mm'],predicted_above_floor=min(trace[:h])>=x['floor_mm'],actual_min_AW=min(z['AW_mm'] for z in data[i+1:i+h+1]),future_stress_8_21=sum(z['stress']>.05 for z in data[i+8:i+22]))
    rows.append(row)
    if edited:triggers.append(row)
   if edited:
    # Soil response should start on the next action-day state; do not infer crop-field timestamps.
    lag.append(dict(year=year,date=x['date'],next_state_date=data[i+1]['date'] if i+1<len(data) else None,AW_now=x['AW_mm'],AW_next=data[i+1]['AW_mm'] if i+1<len(data) else None))
d=pd.DataFrame(rows);d.to_csv(O/'all_prediction_windows.csv',index=False);pd.DataFrame(triggers).to_csv(O/'trigger_windows.csv',index=False)
def summarize(g):
 return dict(n=len(g),bias=g.error.mean(),MAE=g.error.abs().mean(),RMSE=float(np.sqrt((g.error**2).mean())),max_overestimate=max(0.,g.error.max()),q95_error=g.error.quantile(.95),q05_error=g.error.quantile(.05),overestimate_count=int((g.error>0).sum()))
summ=[]
for (year,arm,h),g in d[d.eligible].groupby(['year','arm','horizon']):summ.append(dict(year=int(year),arm=arm,horizon=int(h),**summarize(g)))
pd.DataFrame(summ).to_csv(O/'error_summary_by_year.csv',index=False)
pooled=[]
for h,g in d[d.eligible].groupby('horizon'):pooled.append(dict(horizon=int(h),**summarize(g)))
pd.DataFrame(pooled).to_csv(O/'error_summary_pooled_descriptive.csv',index=False)
# 2016: compare frozen demand proxy to actual ET proxy on the same action-state horizon.
et=[]
for arm in ['control','conservative']:
 p=R/'five_site_masked_r3_forecast/runs_loss2016_probe_20261128/DQN/HL/remaining/2016'/arm/'decisions.json'
 data=json.loads(p.read_text());sources.append(str(p.relative_to(R)))
 for i,x in enumerate(data):
  for h in [1,2,7]:
   if i+h>=len(data):continue
   future=data[i+1:i+h+1];actual=sum(float(z['raw_state']['ep'])+float(z['raw_state']['es']) for z in future)
   eo=sum(float(z['raw_state']['eo']) for z in future)
   et.append(dict(arm=arm,date=x['date'],horizon=h,edited=x['applied']!=x['policy'],demand_proxy_total=x['demand_proxy']*h,actual_ET_proxy=actual,potential_EO=eo,proxy_minus_actual=x['demand_proxy']*h-actual))
pd.DataFrame(et).to_csv(O/'2016_ET_proxy_comparison.csv',index=False)
fixed=[];timing=[]
for arm in ['control','conservative']:
 p=R/'five_site_masked_r3_forecast/runs_loss2016_probe_20261128/DQN/HL/remaining/2016'/arm/'decisions.json';data=json.loads(p.read_text())
 valid_pairs=[(a,b) for a,b in zip(data,data[1:]) if (pd.Timestamp(b['date'])-pd.Timestamp(a['date'])).days==1]
 timing.append(dict(arm=arm,n=len(valid_pairs),raw_next_rain_matches_current_forecast=sum(abs(float(b['raw_state']['rain'])-a['rain'][0])<1e-4 for a,b in valid_pairs)))
 for i,x in enumerate(data):
  if x['date']!='2016-06-30':continue
  z=x['raw_state'];depth=np.asarray(z['dlayr'],float).ravel();ll=np.asarray(z['ll'],float).ravel();dul=np.asarray(z['dul'],float).ravel();root=float(z['rtdep'])
  weights=np.minimum(depth,np.maximum(0,root-np.r_[0,np.cumsum(depth[:-1])]))*10
  water=min(x['TAW_mm'],x['AW_mm']+x['applied']//4*15);trace=[]
  for rr in x['rain']:
   er=min(.5*rr,15.,max(0,x['TAW_mm']-water));water=max(0,min(x['TAW_mm'],water+er)-x['demand_proxy']);trace.append(water)
  for h in [1,2,7]:
   later=data[i+h]['raw_state'];sw=np.asarray(later['sw'],float).ravel();actual=float(np.dot(np.clip(sw-ll,0,dul-ll),weights))
   fixed.append(dict(arm=arm,date=x['date'],horizon=h,predicted_AW=trace[h-1],actual_AW_fixed_root=actual,error_fixed_root=trace[h-1]-actual,actual_AW_growing_root=data[i+h]['AW_mm'],root_expansion_contribution=data[i+h]['AW_mm']-actual))
pd.DataFrame(fixed).to_csv(O/'2016_fixed_root_event.csv',index=False)
(O/'soil_timing_check.json').write_text(json.dumps(timing,indent=2),encoding='utf-8')
(O/'input_manifest.json').write_text(json.dumps(dict(sources=sources,no_new_simulation=True,no_parameter_changes=True,unique_seasons=8,raw_probes_duplicate_2016=True),indent=2),encoding='utf-8')
print(pd.DataFrame(pooled).to_string(index=False));print(pd.DataFrame(triggers)[['year','date','horizon','error','eligible','capacity_change','later_irrigation']].to_string(index=False))
print(pd.DataFrame(et).query('edited').to_string(index=False))
print(pd.DataFrame(fixed).to_string(index=False));print(timing)
