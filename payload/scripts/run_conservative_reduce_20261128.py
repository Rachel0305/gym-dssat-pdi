from pathlib import Path
import json,csv,subprocess
R=Path(__file__).resolve().parents[1];O=R/'results/forecast_conservative_reduce_20261128';O.mkdir(exist_ok=True)
B=R/'five_site_masked_r3_forecast/runs_conservative_reduce_20261128/DQN/HL'
rows=[]
for year in [2023,2014,2015,2016]:
 pair=[]
 for arm in ['control','conservative']:
  d=B/('smoke' if year==2023 else 'remaining')/str(year)/arm
  if not (d/'replay.ok').exists():
   cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-w','/workspaces/gym-dssat-pdi','nifty_taussig','/opt/gym_dssat_pdi/bin/python','five_site_masked_r3_forecast/local_conservative_reduce_20261128.py',arm,'HL','DQN',str(year)]
   with (O/f'{year}_{arm}.log').open('w',encoding='utf-8') as f:subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
  v=list(csv.DictReader(next(d.rglob('validation.csv')).open(encoding='utf-8-sig')))[0];rec=json.loads((d/'decisions.json').read_text())
  row=dict(year=year,arm=arm,yield_kg_ha=float(v['final_grnwt']),irrigation_mm=sum(x['applied']//4*15 for x in rec),nitrogen_kg_ha=sum(x['applied']%4*40 for x in rec),stress_days=sum(x['stress']>.05 for x in rec),edits=sum(x['applied']!=x['policy'] for x in rec))
  pair.append(row);rows.append(row);print(json.dumps(row),flush=True)
 c,t=pair;t['yield_delta']=t['yield_kg_ha']-c['yield_kg_ha'];t['water_delta']=t['irrigation_mm']-c['irrigation_mm'];t['nitrogen_delta']=t['nitrogen_kg_ha']-c['nitrogen_kg_ha'];t['strict_pass']=t['yield_delta']>=0 and t['water_delta']<=0 and t['nitrogen_delta']<=0
 (O/'comparison.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with (O/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
 if not t['strict_pass']:
  (O/'gate_status.json').write_text(json.dumps(dict(status='failed_stopped',year=year,reason='strict yield/resource gate'),indent=2));break
else:(O/'gate_status.json').write_text(json.dumps(dict(status='completed',years=[2023,2014,2015,2016]),indent=2))
