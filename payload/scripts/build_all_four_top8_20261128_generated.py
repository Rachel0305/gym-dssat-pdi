from pathlib import Path
import pandas as pd
import numpy as np
import json,ast,subprocess,sys,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
R=Path(__file__).resolve().parents[1];root=R/'results/five_site_selected_policy_comparison'
B=R/'results/top8_all_four_three_sets_20261128'
annual=B/'annual_site_panels';dailyout=B/'case_year_panels_2023'
for p in [annual,dailyout]:p.mkdir(exist_ok=True)
models=pd.read_csv(B/'selected_models.csv')
seasons=pd.concat([pd.read_csv(p) for p in (B/'replays').glob('*/*/*/seasons.csv')],ignore_index=True)
assert len(seasons)==1200
seasons['PFP_N']=seasons.PFP_N_kg_kg
cols=['yield_kg_ha','irrigation_mm','nitrogen_kg_ha','WP_ET_kg_m3','PFP_N']
prior=root/'annual_site_panels_multiseed_expert_gray'
old=pd.read_csv(prior/'annual_seed_means.csv')
old=old[old.method.isin(['PPO Top 8','Expert'])]
g=seasons.groupby(['site','method','year']);means=g[cols].mean().join(g.size().rename('policies')).join(g.PFP_N.count().rename('PFP_N_valid')).reset_index()
sd=g[cols].std().add_suffix('_sd').reset_index();sd.to_csv(annual/'seed_standard_deviations.csv',index=False)
means=pd.concat([old,means],ignore_index=True)
means.to_csv(annual/'annual_seed_means.csv',index=False)
seasons.to_csv(annual/'selected_seed_year_metrics.csv',index=False)
climate=pd.read_csv(prior/'all_sites_annual_climate.csv')
src=(R/'scripts/plot_annual_site_multiseed.py').read_text(encoding='utf-8-sig');plot=src[src.index('labels='):].replace('"SAC"','"DQN"')
plot=plot.replace('zip(axes.flat,cols,labels)','zip(list(axes.flat)[1:],cols,labels)').replace('chr(97+ix)','chr(98+ix)').replace('ax=axes.flat[5]','ax=axes.flat[0]').replace('"(f)"','"(a)"')
plot=plot.replace(' fig.legend(*axes.flat[0].get_legend_handles_labels(),',' fig.legend(*axes.flat[1].get_legend_handles_labels(),')
plot=plot.replace('Annual means across selected policy runs','Annual means across eight selected seeds').replace('fig.tight_layout(rect=(0,.07,1,.9))','fig.subplots_adjust(left=.09,right=.96,bottom=.10,top=.88,wspace=.40,hspace=.20)')
out=annual;exec(plot)
# Original case-selection feature definitions and qualification gates.
tree=ast.parse((R/'scripts/plot_five_site_sac_selected_cases.py').read_text(encoding='utf-8-sig'))
ns={'pd':pd,'measure':{'i':('irrigation_executed_mm',15),'n':('nitrogen_executed_kg_ha',40)}}
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='features'],type_ignores=[]),'features','exec'),ns);features=ns['features']
template=root/'case_year_panels_seven_scenarios_2023_yc_sac_final'
refs=pd.read_csv(template/'checkpoint_sources_and_events.csv');refs=refs[refs.method.isin(['PPO'])].copy()
fields=['date','rainfall_mm','irrigation_executed_mm','nitrogen_executed_kg_ha','water_stress_index_wspd','nitrogen_stress_index_nstd','soil_water_mm','policy']
selected=[];rankings=[]
for site in ['FQ','HL','LC','SY','YC']:
 original=pd.read_csv(template/f'{site}_2023_daily.csv',keep_default_na=False)
 peers=[features(part)[0] for name,part in original.groupby('policy') if name in ['PPO','A2C','R3']]
 parts=[original[~original.policy.isin(['SAC','R3','A2C'])]]
 for method in ['R3','DQN','A2C']:
  candidates=[]
  for row in models[(models.site==site)&(models.method==method)].itertuples():
   dest=B/'replays'/site/method/f'{row.step}_{row.seed}'
   s=pd.read_csv(dest/'seasons.csv');streams={year:features(pd.read_csv(dest/str(year)/'daily.csv')) for year in range(2014,2024)}
   f,signature=streams[2023];case=s[s.year.eq(2023)].iloc[0]
   candidates.append(dict(site=site,method=method,seed=row.seed,step=row.step,source=str((dest/'2023/daily.csv').relative_to(R)),model=row.model,case_yield=case.yield_kg_ha,ten_year_yield=s.yield_kg_ha.mean(),unique_schedules=len(set(x[1] for x in streams.values())),frequent_small_years=sum(x[0]['i_frequent'] or x[0]['n_frequent'] for x in streams.values()),zero_input_years=int((s.irrigation_mm.eq(0)&s.nitrogen_kg_ha.eq(0)).sum()),**f))
  t=pd.DataFrame(candidates);dims=[f'{p}_{k}' for p in ['i','n'] for k in ['count','total','first','early']]
  v=pd.concat([t[dims],pd.DataFrame(peers)[dims]],ignore_index=True);span=(v.max()-v.min()).replace(0,np.nan)
  t['distinctiveness']=[min(((row[dims].astype(float)-pd.Series(peer)[dims]).abs()/span).mean() for peer in peers) for _,row in t.iterrows()];t.distinctiveness=t.distinctiveness.fillna(0)
  t['outcome_balance']=.5*t.case_yield.rank(pct=True)+.25*t.i_total.rank(pct=True,ascending=False)+.25*t.n_total.rank(pct=True,ascending=False)
  t['yield_floor']=(t.case_yield>=.75*t.case_yield.max())&(t.ten_year_yield>=.75*t.ten_year_yield.max())
  t['qualified']=t.yield_floor&t.unique_schedules.gt(1)&t.frequent_small_years.le(2)&t.zero_input_years.lt(5)&~t.i_frequent&~t.n_frequent&(t.i_total+t.n_total).gt(0)
  t['combined']=.7*t.outcome_balance+.3*t.distinctiveness.rank(pct=True)
  t=t.sort_values(['qualified','yield_floor','combined','ten_year_yield','step','seed'],ascending=[False,False,False,False,True,True]);rankings.append(t)
  winner=t.iloc[0];selected.append(winner.to_dict());part=pd.read_csv(R/winner.source).assign(policy=method);parts.append(part[fields])
 pd.concat(parts,ignore_index=True).to_csv(dailyout/f'{site}_2023_daily.csv',index=False)
pd.concat(rankings).to_csv(B/'representative_candidate_ranking.csv',index=False)
selected=pd.DataFrame(selected);selected.to_csv(B/'selected_representatives.csv',index=False)
code=(R/'scripts/plot_current_case_year_panels.py').read_text(encoding='utf-8-sig').split('annual=root/')[0]
code=code.replace('source=root/"sac_case_selection"',f'source=Path({str(dailyout)!r})').replace('out=root/"case_year_panels_no_dqn_null"','out=source')
code=code.replace('selected=pd.read_csv(source/"sac_selected.csv").set_index("site")',"selected=pd.DataFrame({'site':['FQ','HL','LC','SY','YC'],'year':[2023]*5}).set_index('site')")
code=code.replace('"SAC":"SAC"','"DQN":"DQN"').replace('for site, record in selected.iterrows():',"labels={k:labels[k] for k in ['R3','PPO','A2C','DQN','official_extension_expert','recorded_farmer_template','dssat_auto_external_n']}\nfor site, record in selected.iterrows():")
exec(compile(code,'case_layout','exec'),dict(globals()))
# Create paper-like source records for all four algorithms for the seven-day rule.
P=root/'all_four_top8_rain7_20261128';P.mkdir(exist_ok=True);records=[]
for row in refs.itertuples():
 records.append(dict(site=row.site,method=row.method,seed=row.seed,step=row.step,source=row.source))
for row in selected.itertuples():
 dest=P/row.site/row.method;dest.mkdir(parents=True,exist_ok=True)
 shutil.copy2(R/row.source,dest/'daily.csv')
 season=seasons[(seasons.site==row.site)&(seasons.method==row.method)&(seasons.seed==row.seed)&(seasons.year==2023)].iloc[0]
 (dest/'season.json').write_text(json.dumps(dict(model=row.model,yield_kg_ha=season.yield_kg_ha)))
 records.append(dict(site=row.site,method=row.method,seed=int(row.seed),step=int(row.step),source=(dest/'daily.csv').relative_to(R).as_posix()))
pd.DataFrame(records).to_csv(P/'checkpoint_sources_and_events.csv',index=False)
FD=R/'forecast_desk/all_four_top8_rain7_20261128';FD.mkdir(exist_ok=True)
forecast=[]
for row in records:
 site,method=row['site'],row['method'];run=R/'five_site_masked_r3_forecast/runs_all_four_top8_rain7_20261128'/method/site/'smoke'
 previous_refs=pd.read_csv(root/'top8_rain7_20261127/checkpoint_sources_and_events.csv')
 match=previous_refs[(previous_refs.site==site)&(previous_refs.method==method)&(previous_refs.seed==row['seed'])&(previous_refs.step==row['step'])]
 if len(match)==1:
  previous_run=R/'five_site_masked_r3_forecast/runs_top8_rain7_20261127'/method/site/'smoke'
  if all((previous_run/arm/'replay.ok').exists() for arm in ['control','skip']):
   run=previous_run
 for arm in ['control','skip']:
  if (run/arm/'replay.ok').exists():continue
  print('FORECAST',site,method,arm,flush=True)
  cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-w','/workspaces/gym-dssat-pdi','nifty_taussig','/opt/gym_dssat_pdi/bin/python','five_site_masked_r3_forecast/local_all_four_top8_rain7_20261128.py',arm,site,method,'2023']
  with (FD/f'{site}_{method}_{arm}.log').open('w') as log:subprocess.run(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT,check=True)
 code=(R/'forecast_desk/plot_rain_gate_097.py').read_text(encoding='utf-8-sig').replace('case_year_panels_seven_scenarios_2023_yc_sac_final','all_four_top8_rain7_20261128').replace('runs_local_097cb','runs_all_four_top8_rain7_20261128').replace("d=Path('forecast_desk')",f'd=Path({str(FD)!r})')
 code=code.replace("run=Path('five_site_masked_r3_forecast/runs_all_four_top8_rain7_20261128')/method/site/'smoke/skip'",'run=Path('+repr(str(run/'skip'))+')')
 sys.argv=['plot',site,method];exec(compile(code,'forecast_plot','exec'),{'__name__':'__main__'})
 pair={arm:pd.read_csv(next((run/arm).rglob('validation.csv'))).iloc[0] for arm in ['control','skip']};a,b=pair['control'],pair['skip']
 forecast.append(dict(site=site,method=method,seed=row['seed'],step=row['step'],yield_before=a.final_grnwt,yield_after=b.final_grnwt,irrigation_before=a.total_irrigation,irrigation_after=b.total_irrigation,n_before=a.total_n,n_after=b.total_n))
pd.DataFrame(forecast).to_csv(FD/'paired_metrics.csv',index=False)
html='<meta charset="utf-8"><title>Top8代表策略 7天规则辅助</title><style>body{font-family:Arial;max-width:1200px;margin:30px auto}img{width:100%}td,th{padding:6px;border:1px solid #ccc}table{border-collapse:collapse}</style><h1>2023 四算法五站：7天降雨规则辅助</h1><p>当天及未来六天累计降雨严格大于5mm时取消合法灌溉，保留当次拟议施氮，后续冻结模型闭环。不是模型自主利用预报。R3/DQN代表策略从产量Top8选择；PPO/A2C沿用原单年模型。未通过全部代表筛选门槛的候选见排名表。仅2023年，不作普遍保产结论。</p>'+pd.DataFrame(forecast).to_html(index=False)+'<nav>'+''.join(f'<a href="#{m}">{m}</a> ' for m in ['R3','PPO','A2C','DQN'])+'</nav>'
for m in ['R3','PPO','A2C','DQN']:
 html+=f'<h2 id="{m}">{m}</h2>'
 for site in ['FQ','HL','LC','SY','YC']:
  name=f'097_{site}_{m}_2023/{site}_{m}_2023_original_vs_rain_rule'
  html+=f'<h3>{site}</h3><a href="{name}.pdf">PDF</a><img src="{name}.png">'
(FD/'index.html').write_text(html,encoding='utf-8')
(B/'delivery.json').write_text(json.dumps(dict(status='complete',annual=str(annual),daily=str(dailyout),forecast=str(FD/'index.html')),indent=2))
print('ALL THREE SETS COMPLETE',flush=True)
