from pathlib import Path
import sys,json,shutil,hashlib
import numpy as np
from datetime import date,timedelta
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'five_site_masked_r3_forecast'))
from forecast_rain import read_wth_rows
B=R/'results/two_layer_7_14_pilot_20261129';B.mkdir(exist_ok=True)
src=R/'DSSAT_auto_validation/multisite_new_cultivar_inputs_013_lowIC_manual/HL';t0=date(2023,6,17);cut=t0+timedelta(days=13)
actual=read_wth_rows([src/'CNHL2301.WTH']);historical={y:read_wth_rows([src/f'CNHL{y%100:02d}01.WTH']) for y in range(2004,2014)};features=['rain','tmax','tmin','srad']
scale=np.std([[r[k] for k in features] for w in historical.values() for r in w.values()],axis=0);scale=np.maximum(scale,1e-6)
days=[d for d in actual if date(2023,5,1)<=d<=cut]
def dtw(a,b):
 n=len(a);prev=np.full(n+1,np.inf);prev[0]=0
 for i in range(1,n+1):
  row=np.full(n+1,np.inf)
  for j in range(max(1,i-7),min(n,i+7)+1):row[j]=abs(a[i-1]-b[j-1])+min(prev[j],row[j-1],prev[j-1])
  prev=row
 return float(prev[n])
scores=[]
for y,w in historical.items():
 aa=np.array([[actual[d][k] for k in features] for d in days])/scale
 bb=np.array([[w[date(y,d.month,d.day)][k] for k in features] for d in days])/scale
 costs=[dtw(aa[:,j],bb[:,j]) for j in range(4)];scores.append(dict(year=y,DTW=sum(costs),feature_costs=costs))
winner=min(scores,key=lambda x:(x['DTW'],x['year']))['year'];dest=B/'forecast14_analogue_inputs/HL'
if not dest.exists():shutil.copytree(src,dest)
lines=(src/'CNHL2301.WTH').read_text(encoding='utf-8-sig').splitlines();output=[];replaced=0
for line in lines:
 tok=line.split()
 if len(tok)>=5 and tok[0].isdigit() and len(tok[0])==7:
  d=date(2023,1,1)+timedelta(days=int(tok[0][-3:])-1)
  if d>cut:
   z=historical[winner][date(winner,d.month,d.day)];line=f'{tok[0]} {z["srad"]:5.1f} {z["tmax"]:5.1f} {z["tmin"]:5.1f} {z["rain"]:5.1f}';replaced+=1
 output.append(line)
(dest/'CNHL2301.WTH').write_text('\n'.join(output)+'\n',encoding='utf-8')
merged=read_wth_rows([dest/'CNHL2301.WTH']);assert all(merged[d]==actual[d] for d in days)
assert all(merged[d]==historical[winner][date(winner,d.month,d.day)] for d in actual if d>cut)
manifest=dict(site='HL',year=2023,seed=3,checkpoint=100000,t0=t0.isoformat(),forecast_end=cut.isoformat(),short_days=7,update_days=14,analogue_year=winner,scores=scores,replaced_future_days=replaced,features=features,ET0_replaced_by_SRAD=True,perfect_weather=True,actual_input=src.relative_to(R).as_posix(),forecast_input=dest.parent.relative_to(R).as_posix(),forecast_wth_sha256=hashlib.sha256((dest/'CNHL2301.WTH').read_bytes()).hexdigest(),source_pdf_sha256=hashlib.sha256((R/'references/An integrated meteorological adaptive simulation-optimization framework for real-time irrigation scheduling considering perfect weather forecasts.pdf').read_bytes()).hexdigest())
(B/'design.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print('ANALOGUE',winner,'REPLACED',replaced)
