from pathlib import Path
import pandas as pd,json,re
from PIL import Image
R=Path.cwd();B=R/'results/top8_all_four_three_sets_20261128';F=R/'forecast_desk/all_four_top8_rain7_20261128';P=R/'results/five_site_selected_policy_comparison'
s=pd.read_csv(B/'selected_models.csv');a=pd.read_csv(B/'annual_site_panels/selected_seed_year_metrics.csv');assert len(a)==1200 and len(s)==120
assert set(zip(s.site,s.method,s.seed))==set(zip(a.site,a.method,a.seed))
expected=pd.read_csv(R/'results/a2c_top8_yield_aligned_20261128/selected_top8.csv');assert set(zip(expected.site,expected.seed))==set(zip(s[s.method.eq('A2C')].site,s[s.method.eq('A2C')].seed))
means=pd.read_csv(B/'annual_site_panels/annual_seed_means.csv');old=pd.read_csv(P/'annual_site_panels_multiseed_expert_gray/annual_seed_means.csv');cols=['site','method','year','yield_kg_ha','irrigation_mm','nitrogen_kg_ha','WP_ET_kg_m3','PFP_N']
assert means[means.method.eq('PPO Top 8')][cols].reset_index(drop=True).equals(old[old.method.eq('PPO Top 8')][cols].reset_index(drop=True))
refs=pd.read_csv(P/'all_four_top8_rain7_20261128/checkpoint_sources_and_events.csv');prev=pd.read_csv(P/'top8_rain7_20261127/checkpoint_sources_and_events.csv');pairs=pd.read_csv(F/'paired_metrics.csv');assert len(refs)==20 and len(pairs)==20
reused=0
for row in refs.itertuples():
 run=R/'five_site_masked_r3_forecast/runs_all_four_top8_rain7_20261128'/row.method/row.site/'smoke'
 match=prev[(prev.site==row.site)&(prev.method==row.method)&(prev.seed==row.seed)&(prev.step==row.step)]
 if len(match)==1:
  candidate=R/'five_site_masked_r3_forecast/runs_top8_rain7_20261127'/row.method/row.site/'smoke'
  if all((candidate/arm/'replay.ok').exists() for arm in ['control','skip']):run=candidate;reused+=1
 for arm in ['control','skip']:
  assert (run/arm/'replay.ok').exists()
  logs=json.loads((run/arm/'decisions.json').read_text());assert all(len(x['rain'])==7 for x in logs)
  for x in logs:
   if x['cancelled']:assert sum(x['rain'])>5 and x['applied']==x['policy']%4 and x['mask'][x['applied']]
  v=pd.read_csv(next((run/arm).rglob('validation.csv')));assert v.checkpoint_step.eq(row.step).all()
for site in ['FQ','HL','LC','SY','YC']:
 d=pd.read_csv(B/f'case_year_panels_2023/{site}_2023_daily.csv');assert d.policy.nunique()==7 and 'SAC' not in set(d.policy)
images=list((B/'annual_site_panels').glob('*.png'))+list((B/'case_year_panels_2023').glob('*.png'))+list(F.glob('*/*.png'));assert len(images)==30
for p in images:
 with Image.open(p) as im:im.verify()
for link in re.findall(r'(?:href|src)="([^"]+)"',(F/'index.html').read_text(encoding='utf-8')):
 if not link.startswith('#'):assert (F/link).exists()
report=dict(status='PASS',annual_seasons=1200,selected_models=120,annual_figures=5,case_figures=5,forecast_figures=20,seven_day_pairs=20,reused_forecast_pairs=reused,new_forecast_pairs=20-reused,ppo_source_unchanged=True)
(B/'delivery_audit.json').write_text(json.dumps(report,indent=2));print(report)
