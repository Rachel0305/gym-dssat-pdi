import json,csv,statistics
from pathlib import Path
root=Path.cwd(); src=root/'results/sy_forecast_seed0_100k_091_20261022'; out=root/'results/sy_forecast_result_audit_092_20261022';out.mkdir(exist_ok=False)
allrows=[];events=[]
for ck in [25000,50000,75000,100000]:
 for year in range(2014,2024):
  tag=f'eval_{ck}_{year}'; rows=[json.loads(s) for s in (src/f'{tag}_steps.jsonl').read_text().splitlines()]; summary=json.loads((src/f'{tag}_summary.json').read_text())
  i=sum(r['I'] for r in rows);n=sum(r['N'] for r in rows)
  assert i==summary['I'] and n==summary['N'] and len(rows)==summary['steps']
  assert rows[-1]['terminated'] and not rows[-1]['truncated']
  assert all(r['mask'][r['action']] for r in rows)
  assert all(abs(r['post_totir']-r['total_I'])<1e-4 for r in rows)
  assert abs(summary['PFP_N']-summary['yield_kg_ha']/n)<1e-8 if n else summary['PFP_N'] is None
  allrows.append(dict(checkpoint=ck,year=year,yield_kg_ha=summary['yield_kg_ha'],I=i,N=n,PFP_N=summary['PFP_N']))
  if ck==100000 and year in [2018,2023]:
   for r in rows:
    if r['I'] or r['N']:events.append({k:r[k] for k in ['date','I','N','action','total_I','total_N','pre_action_raw_forecast']}|dict(year=year))
pairs=list(csv.DictReader((src/'paired_year_comparison.csv').open(encoding='utf-8-sig')))
for r in allrows:
 b=next(b for b in pairs if int(b['checkpoint'])==r['checkpoint'] and int(b['year'])==r['year'])
 for k,bk in [('yield_kg_ha','forecast_yield'),('I','forecast_I'),('N','forecast_N')]:assert abs(r[k]-float(b[bk]))<1e-8
basepf=statistics.mean(float(b['baseline_PFP_N']) for b in pairs if int(b['checkpoint'])==100000 and b['baseline_PFP_N'])
(out/'audit.json').write_text(json.dumps(dict(status='passed',evaluations_checked=40,checks=['legal actions','normal termination','dose sums','recorded irrigation cumulative','PFP_N recomputation','paired table consistency'],limitation='Yield taken from archived DSSAT-derived summaries; raw Summary.OUT not independently reparsed',baseline_mean_annual_PFP_N=basepf,forecast_mean_annual_PFP_N=statistics.mean(r['PFP_N'] for r in allrows if r['checkpoint']==100000)),indent=2))
(out/'2018_2023_forecast_management_events.json').write_text(json.dumps(events,ensure_ascii=False,indent=2))
print((out/'audit.json').read_text())
