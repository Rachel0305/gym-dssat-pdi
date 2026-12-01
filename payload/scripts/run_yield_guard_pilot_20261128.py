from pathlib import Path
import subprocess,json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'results/forecast_yield_guard_pilot_20261128';O.mkdir(exist_ok=True)
run=R/'five_site_masked_r3_forecast/runs_yield_guard_pilot_20261128/DQN/HL/smoke'
rows=[]
for arm in ['control','protected','blind']:
 if not (run/arm/'replay.ok').exists():
  cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-w','/workspaces/gym-dssat-pdi','nifty_taussig','/opt/gym_dssat_pdi/bin/python','five_site_masked_r3_forecast/local_yield_guard_pilot_20261128.py',arm,'HL','DQN','2023']
  print('RUN',arm,flush=True)
  with (O/f'{arm}.log').open('w') as f:subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
 v=pd.read_csv(next((run/arm).rglob('validation.csv'))).iloc[0];logs=json.loads((run/arm/'decisions.json').read_text())
 rows.append(dict(arm=arm,yield_kg_ha=v.final_grnwt,irrigation_mm=v.total_irrigation,nitrogen_kg_ha=v.total_n,economic_score=.158*v.final_grnwt-1.1*v.total_irrigation-.79*v.total_n,stress_days=sum(x['stress']>.05 for x in logs),interventions=sum(x['policy']!=x['applied'] for x in logs),recoveries=sum(x['reason']=='recovery' for x in logs),emergencies=sum(x['reason']=='emergency' for x in logs)))
old=R/'five_site_masked_r3_forecast/runs_top8_rain7_20261127/DQN/HL/smoke/skip'
v=pd.read_csv(next(old.rglob('validation.csv'))).iloc[0];logs=json.loads((old/'decisions.json').read_text())
rows.append(dict(arm='skip7_existing',yield_kg_ha=v.final_grnwt,irrigation_mm=v.total_irrigation,nitrogen_kg_ha=v.total_n,economic_score=.158*v.final_grnwt-1.1*v.total_irrigation-.79*v.total_n,stress_days=sum(x['stress']>.05 for x in logs),interventions=sum(x['policy']!=x['applied'] for x in logs)))
d=pd.DataFrame(rows);base=d[d.arm.eq('control')].iloc[0]
d['yield_delta_pct']=100*(d.yield_kg_ha/base.yield_kg_ha-1)
d['strict_pass']=(d.yield_kg_ha>=base.yield_kg_ha)&(d.irrigation_mm<=base.irrigation_mm)&(d.nitrogen_kg_ha<=base.nitrogen_kg_ha)
d.to_csv(O/'comparison.csv',index=False)
fig,axes=plt.subplots(1,3,figsize=(12,4))
for ax,col in zip(axes,['yield_kg_ha','irrigation_mm','nitrogen_kg_ha']):
 ax.bar(d.arm,d[col]);ax.set_title(col);ax.tick_params(axis='x',rotation=25)
fig.tight_layout();fig.savefig(O/'comparison.png',dpi=180);plt.close(fig)
for arm in ['protected','blind']:
 logs=json.loads((run/arm/'decisions.json').read_text());assert all(len(x['rain'])==7 and x['mask'][x['applied']] and x['applied']%4==x['policy']%4 for x in logs)
print(d.to_string(index=False));(O/'complete.json').write_text(json.dumps({'status':'complete','scope':'HL DQN seed3 100000 2023 diagnostic only','no_training':True}))
