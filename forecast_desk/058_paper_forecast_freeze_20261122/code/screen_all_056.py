import csv
from pathlib import Path
d=Path('forecast_desk/053_all_four_checkpoints_2023')
o=Path('forecast_desk/056_screen_all_2023')
o.mkdir(exist_ok=True)
def read(name):
 with (d/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
key=lambda r:(r['algorithm'],r['site'])
base={key(r):r for r in read('selected_four_algorithms.csv')}
rows=[]
for r in read('all_checkpoints_four_algorithms.csv'):
 b=base[key(r)]
 dy=float(r['yield_2023'])-float(b['baseline_yield'])
 di=float(r['irrigation_mm'])-float(b['baseline_irrigation'])
 dn=float(r['nitrogen_kg_ha'])-float(b['baseline_nitrogen'])
 avoided=int(b['baseline_hits'])>0 and int(r['hits'])==0 and float(r['irrigation_mm'])>0
 rows.append({**r, **{k:b[k] for k in ('baseline_hits','baseline_yield','baseline_irrigation','baseline_nitrogen')},'delta_yield':dy,'delta_irrigation':di,'delta_nitrogen':dn,'avoidance_improved':avoided,'strict':avoided and dy>=0,'within_1pct':avoided and float(r['yield_change_pct'])>=-1,'no_extra_inputs':di<=0 and dn<=0,'figure':f"{r['algorithm']}_{r['site']}_{r['step']}_2023.png"})
assert len(rows)==80 and len(base)==20 and len({(*key(r),r['step']) for r in rows})==80
assert all((d/r['figure']).is_file() for r in rows)
with (o/'screen_all_80.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for k,b in sorted(base.items()):
 g=[r for r in rows if key(r)==k]
 print(k,b['baseline_hits'],[(r['step'],r['hits'],round(r['delta_yield'],2),r['delta_irrigation'],r['delta_nitrogen']) for r in g if r['avoidance_improved']])
print('counts',[(flag,sum(r[flag] for r in rows),len({key(r) for r in rows if r[flag]}),sum(r[flag] and r['no_extra_inputs'] for r in rows)) for flag in ('strict','within_1pct')])
