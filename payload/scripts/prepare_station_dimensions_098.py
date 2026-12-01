from pathlib import Path
import json,zipfile,hashlib,ast
r=Path('.');p=json.loads((r/'configs/four_site_forecast_097.json').read_text());p['output_root']='results/four_site_forecast_098_20261023'
for site,x in p['sites'].items():
 dims=[]
 for m in x['baseline_models'].values():
  with zipfile.ZipFile(m) as z:d=json.loads(z.read('data'))
  dims.append(d['observation_space']['_shape'][0])
 assert len(set(dims))==1
 x['base_observation_dim']=dims[0]
s=(r/'scripts/run_four_site_forecast_097.py').read_text().replace('four_site_forecast_097','four_site_forecast_098')
s=s.replace("STATION=SPEC['station']","STATION=SPEC['station']\nBASE_DIM=SPEC['base_observation_dim']")
s=s.replace('(37,)','(BASE_DIM+12,)').replace('(25,)','(BASE_DIM,)').replace('obs[25:]','obs[BASE_DIM:]').replace('obs[:25]','obs[:BASE_DIM]').replace('range(37)','range(BASE_DIM+12)')
s=s.replace("obs,info=env.reset()\n            for j in range(8):\n                check_observation(env,obs)\n                obs,rew,term,trunc,info=env.step(0)\n                assert not term and not trunc", "try:\n                obs,info=env.reset()\n                for j in range(8):\n                    check_observation(env,obs)\n                    obs,rew,term,trunc,info=env.step(0)\n                    assert not term and not trunc\n            except BaseException:\n                env.close();raise")
s=s.replace("        completed=[]", "        with (OUT/'training_steps.csv').open() as f:\n            logrows=list(csv.DictReader(f))\n        assert len(logrows)==ACTUAL\n        assert all(len(row)==10+BASE_DIM+12 and None not in row and int(row['legal_count'])>0 for row in logrows)\n        dump('training_log_gate.json',dict(status='passed',rows=len(logrows),base_dim=BASE_DIM,forecast_dim=12,total_obs_dim=BASE_DIM+12))\n        del logrows\n        completed=[]")
# Runtime environment width must match archive; dimensions alone do not alter features.
s=s.replace("try:return ReleasingForecastWrapper(base,runtime,ec,cfg,STATION,year)", "try:\n            enhanced=ReleasingForecastWrapper(base,runtime,ec,cfg,STATION,year)\n            assert enhanced.base_observation_dim==BASE_DIM\n            return enhanced")
files={'scripts/run_four_site_forecast_098.py':s,'scripts/manage_four_site_forecast_098.py':(r/'scripts/manage_four_site_forecast_097.py').read_text().replace('four_site_forecast_097','four_site_forecast_098').replace('four_site_forecast_098_20261022','four_site_forecast_098_20261023'),'scripts/monitor_forecast_host_memory_098.py':(r/'scripts/monitor_forecast_host_memory_097.py').read_text().replace('four_site_forecast_097_20261022','four_site_forecast_098_20261023')}
for name,source in files.items():
 assert not (r/name).exists();ast.parse(source);(r/name).write_text(source,encoding='utf-8')
for name in files:p['frozen_sha256'][name]=hashlib.sha256((r/name).read_bytes()).hexdigest()
p['repair_note']='098: preserve station-specific base dimensions HL24 LC26 YC22 FQ23; append same12 weather features; verify actual training CSV rows before evaluation. 097 failure preserved.'
c=r/'configs/four_site_forecast_098.json';assert not c.exists();c.write_text(json.dumps(p,ensure_ascii=False,indent=2),encoding='utf-8')
(r/p['output_root']).mkdir()
print({s:x['base_observation_dim'] for s,x in p['sites'].items()})
