from pathlib import Path
import json,subprocess,io
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'results/forecast_root_balance_pilot_20261128';O.mkdir(exist_ok=True)
run=R/'five_site_masked_r3_forecast/runs_root_balance_20261128/DQN/HL/smoke'
control=json.loads((run/'control/decisions.json').read_text())
assert abs(control[0]['profile_water_mm']-135)<1
# The first state has depth=0 and the archived initial SoilWat.OUT has SWTD=135mm.
(O/'field_audit.json').write_text(json.dumps(dict(profile_water_live_mm=control[0]['profile_water_mm'],archived_initial_SWTD_mm=135,root_depth_unit='cm, matches archived PlantGro RDPD metres after x100',depth_unit='cm',content_unit='volumetric',mm_conversion=10),indent=2))
for arm in ['balance','no_forecast']:
 if not (run/arm/'replay.ok').exists():
  cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-w','/workspaces/gym-dssat-pdi','nifty_taussig','/opt/gym_dssat_pdi/bin/python','five_site_masked_r3_forecast/local_root_balance_20261128.py',arm,'HL','DQN','2023']
  print('RUN',arm,flush=True)
  with (O/f'{arm}.log').open('w') as f:subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
rows=[];daily=[]
for arm in ['control','balance','no_forecast']:
 logs=json.loads((run/arm/'decisions.json').read_text());v=pd.read_csv(next((run/arm).rglob('validation.csv'))).iloc[0]
 assert all(len(x['rain'])==7 and x['mask'][x['applied']] and x['applied']%4==x['policy']%4 for x in logs)
 rows.append(dict(arm=arm,yield_kg_ha=v.final_grnwt,irrigation_mm=v.total_irrigation,nitrogen_kg_ha=v.total_n,stress_days=sum(x['stress']>.05 for x in logs),interventions=sum(x['policy']!=x['applied'] for x in logs),increases=sum(x['applied']//4>x['policy']//4 for x in logs),decreases=sum(x['applied']//4<x['policy']//4 for x in logs)))
 daily.append(pd.DataFrame(logs).assign(arm=arm))
d=pd.DataFrame(rows);base=d.iloc[0];d['yield_delta_pct']=100*(d.yield_kg_ha/base.yield_kg_ha-1);d['strict_pass']=(d.yield_kg_ha>=base.yield_kg_ha)&(d.irrigation_mm<=base.irrigation_mm)&(d.nitrogen_kg_ha<=base.nitrogen_kg_ha);d['expert_yield_gap']=d.yield_kg_ha-6511
d.to_csv(O/'comparison.csv',index=False);pd.concat(daily).to_csv(O/'daily_water_balance_decisions.csv',index=False)
fig,axs=plt.subplots(1,3,figsize=(12,4))
for ax,c in zip(axs,['yield_kg_ha','irrigation_mm','stress_days']):ax.bar(d.arm,d[c]);ax.set_title(c);ax.tick_params(axis='x',rotation=20)
fig.tight_layout();fig.savefig(O/'comparison.png',dpi=180);plt.close(fig)
print(d.to_string(index=False));(O/'complete.json').write_text(json.dumps({'status':'complete','scope':'HL DQN seed3 2023','trained':False}))
