from pathlib import Path
import pandas as pd,json,re
from PIL import Image
R=Path.cwd();B=R/'results/top8_dqn_r3_three_sets_20261127';F=R/'forecast_desk/top8_rain7_20261127'
a=pd.read_csv(B/'annual_site_panels/annual_seed_means.csv');assert len(a)==250 and set(a.method)=={'PPO Top 8','A2C','R3','DQN','Expert'}
s=pd.read_csv(B/'selected_models.csv');annual=pd.read_csv(B/'annual_site_panels/selected_seed_year_metrics.csv');assert len(annual)==800
assert set(zip(annual.method,annual.site,annual.seed))==set(zip(s.method,s.site,s.seed))
for site in ['FQ','HL','LC','SY','YC']:
 d=pd.read_csv(B/f'case_year_panels_2023/{site}_2023_daily.csv');assert set(d.policy)=={'R3','DQN','PPO','A2C','official_extension_expert','recorded_farmer_template','dssat_auto_external_n'}
p=pd.read_csv(F/'paired_metrics.csv');assert len(p)==20 and not p.duplicated(['site','method']).any()
for method in ['PPO','A2C','R3','DQN']:
 for site in ['FQ','HL','LC','SY','YC']:
  run=R/'five_site_masked_r3_forecast/runs_top8_rain7_20261127'/method/site/'smoke'
  for arm in ['control','skip']:
   assert (run/arm/'replay.ok').exists()
   decisions=json.loads((run/arm/'decisions.json').read_text());assert all(len(d['rain'])==7 for d in decisions)
   for d in decisions:
    if d['cancelled']:assert sum(d['rain'])>5 and d['applied']==d['policy']%4 and d['mask'][d['applied']]
for image in list(B.glob('annual_site_panels/*.png'))+list(B.glob('case_year_panels_2023/*.png'))+list(F.glob('*/*.png')):
 with Image.open(image) as im:im.verify()
html=(F/'index.html').read_text(encoding='utf-8')
for link in re.findall(r'(?:href|src)="([^"]+)"',html):
 if not link.startswith('#'):assert (F/link).exists()
report={'status':'PASS','annual_panels':5,'case_panels':5,'forecast_panels':20,'paired_replays':40,'seven_day_windows_verified':True,'selected_model_identity_verified':True}
(B/'delivery_audit.json').write_text(json.dumps(report,indent=2));print(report)
print(p[['site','method','yield_before','yield_after','irrigation_before','irrigation_after']].to_string(index=False))
