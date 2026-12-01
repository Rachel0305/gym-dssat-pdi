from pathlib import Path
import subprocess,csv,json
R=Path(__file__).resolve().parents[1]
O=R/'results/forecast_fixed_event_diagnostic_20261128';O.mkdir(exist_ok=True)
rows=[]
for arm in ['control','reduce0','delay0','reduce1','delay1','reduce2','delay2']:
    dest=R/'five_site_masked_r3_forecast/runs_fixed_event_20261128/DQN/HL/smoke'/arm
    if not (dest/'replay.ok').exists():
        cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-w','/workspaces/gym-dssat-pdi','nifty_taussig','/opt/gym_dssat_pdi/bin/python','five_site_masked_r3_forecast/local_fixed_event_20261128.py',arm,'HL','DQN','2023']
        with (O/(arm+'.log')).open('w',encoding='utf-8') as f:
            result=subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:
            rows.append(dict(arm=arm,status='failed'));print(arm,'failed',flush=True)
            if arm=='control':raise RuntimeError('Control gate failed')
            continue
    v=list(csv.DictReader(next(dest.rglob('validation.csv')).open(encoding='utf-8-sig')))[0]
    rec=json.loads((dest/'decisions.json').read_text())
    y=float(v['final_grnwt']);water=sum(r['applied']//4*15 for r in rec);n=sum(r['applied']%4*40 for r in rec)
    if arm=='control':base=y;assert abs(y-5886.426392)<1 and water==105 and n==0
    row=dict(arm=arm,status='ok',yield_kg_ha=y,irrigation_mm=water,nitrogen_kg_ha=n,yield_delta=y-base,yield_delta_pct=(y/base-1)*100,economic=.158*y-1.1*water-.79*n,stress_days=sum(r['stress']>.05 for r in rec),strict_pass=y>=base and water<=105 and n<=0)
    rows.append(row);print(json.dumps(row),flush=True)
keys=list(dict.fromkeys(k for r in rows for k in r))
with (O/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
(O/'comparison.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
