from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R=Path(__file__).resolve().parents[1];out=R/'results/seed_sensitivity_all_four_top8_20261129';out.mkdir(exist_ok=False)
B=R/'results/top8_all_four_three_sets_20261128';old=R/'results/seed_sensitivity_ppo_top8_20261120'
methods=['R3','PPO Top 8','A2C','DQN'];sites=['YC','LC','FQ','SY','HL'];keys=['site','method','regime','seed']
models=pd.read_csv(B/'selected_models.csv')
selected=pd.concat([pd.read_csv(R/'results/dqn_r3_top8_yield_aligned_20261127/selected_top8.csv'),pd.read_csv(R/'results/a2c_top8_yield_aligned_20261128/selected_top8.csv')],ignore_index=True)
assert set(zip(models.site,models.method,models.seed,models.step))==set(zip(selected.site,selected.method,selected.seed,selected.checkpoint))
models.to_csv(out/'selected_models_r3_a2c_dqn.csv',index=False)
annual=pd.read_csv(B/'annual_site_panels/selected_seed_year_metrics.csv');assert len(annual)==1200
assert not annual.duplicated(['site','method','seed','year']).any()
annual['regime']='';annual['PFP_N']=annual.PFP_N_kg_kg
assert np.allclose(annual.WP_ET_kg_m3,annual.yield_kg_ha/(10*annual.ETCP_mm))
assert annual.ETCP_mm.gt(0).all()
ppo=pd.read_csv(R/'results/five_site_selected_policy_comparison/annual_site_panels_multiseed_expert_gray/seed_year_inputs.csv').query("method=='PPO Top 8'").copy()
assert len(ppo)==400
expert_source=pd.read_csv(R/'results/seed_sensitivity_ppo_top8_dqn_20261126/annual_inputs.csv',keep_default_na=False).query("method=='Expert'").copy()
cols=['site','method','regime','seed','year','yield_kg_ha','irrigation_mm','nitrogen_kg_ha','WP_ET_kg_m3','PFP_N']
d=pd.concat([annual[cols],ppo[cols],expert_source[cols]],ignore_index=True);d['regime']=d.regime.fillna('');d['seed']=d.seed.astype(int)
d=d[~(d.site.eq('FQ')&d.year.eq(2018))].copy()
for c in ['yield_kg_ha','irrigation_mm','nitrogen_kg_ha','WP_ET_kg_m3','PFP_N']:d[c]=pd.to_numeric(d[c],errors='raise')
d.loc[d.nitrogen_kg_ha.eq(0),'PFP_N']=np.nan
d['score']=.158*d.yield_kg_ha-1.1*d.irrigation_mm-.79*d.nitrogen_kg_ha
d['zero_n_years']=d.nitrogen_kg_ha.eq(0);d['zero_water_n_years']=d.zero_n_years&d.irrigation_mm.eq(0)
assert not d.duplicated(keys+['year']).any()
assert d.groupby(keys).year.nunique().eq(d.groupby(keys).apply(lambda x:9 if x.name[0]=='FQ' else 10,include_groups=False)).all()
d.to_csv(out/'annual_inputs.csv',index=False)
events=[]
for x in annual.itertuples():
 if x.site=='FQ' and x.year==2018:continue
 path=B/'replays'/x.site/x.method/f'{x.step}_{x.seed}'/str(x.year)/'daily.csv'
 daily=pd.read_csv(path,usecols=['irrigation_executed_mm','nitrogen_executed_kg_ha'])
 totals=daily.sum();assert abs(totals.iloc[0]-x.irrigation_mm)<.01 and abs(totals.iloc[1]-x.nitrogen_kg_ha)<.01,str(path)
 events.append(dict(site=x.site,method=x.method,regime='',seed=x.seed,year=x.year,irrigation_events=int(daily.iloc[:,0].gt(0).sum()),fertilization_events=int(daily.iloc[:,1].gt(0).sum()),source=str(path.relative_to(R))))
prior_events=pd.read_csv(old/'event_counts_annual.csv',keep_default_na=False);prior_events=prior_events[prior_events.method.isin(['PPO Top 8','Expert'])]
e=pd.concat([pd.DataFrame(events),prior_events],ignore_index=True);e=e[~(e.site.eq('FQ')&e.year.eq(2018))].copy();e['regime']=e.regime.fillna('');e.seed=e.seed.astype(int)
e=e.merge(d[keys+['year']],on=keys+['year'],validate='one_to_one');assert len(e)==len(d)
e.to_csv(out/'event_counts_annual.csv',index=False)
metrics=['yield_kg_ha','score','irrigation_mm','nitrogen_kg_ha','WP_ET_kg_m3','PFP_N']
g=d.groupby(keys,dropna=False);seed=g[metrics].mean().join(g[['zero_n_years','zero_water_n_years']].sum()).join(g.PFP_N.count().rename('PFP_N_valid_years')).reset_index()
expert=seed[seed.method.eq('Expert')].set_index('site');seed=seed[seed.method.isin(methods)].copy()
assert len(seed)==160 and seed.groupby(['site','method']).size().eq(8).all() and len(expert)==5
for m in ['yield_kg_ha','score']:seed[m+'_delta_expert']=seed[m]-seed.site.map(expert[m])
seed.to_csv(out/'seed_metrics.csv',index=False);expert.to_csv(out/'expert_reference.csv')
data=pd.concat([seed,expert.reset_index()],ignore_index=True).merge(e.groupby(keys)[['irrigation_events','fertilization_events']].mean().reset_index(),on=keys,validate='one_to_one')
data.to_csv(out/'frequency_efficiency_by_seed.csv',index=False)
cost=data.copy();cost['water_cost']=1.1*cost.irrigation_mm;cost['nitrogen_cost']=.79*cost.nitrogen_kg_ha;cost['input_cost']=cost.water_cost+cost.nitrogen_cost
cost['input_cost_saving_pct']=100*(1-cost.input_cost/cost.site.map(cost[cost.method.eq('Expert')].set_index('site').input_cost))
cost.to_csv(out/'input_cost_by_seed.csv',index=False)
summary=[]
for (site,method),q in data.groupby(['site','method']):
 for metric in metrics+['irrigation_events','fertilization_events']:
  v=q[metric].dropna();summary.append(dict(site=site,method=method,metric=metric,valid_seeds=len(v),mean=v.mean(),sd=v.std(ddof=1)))
pd.DataFrame(summary).to_csv(out/'site_seed_dispersion.csv',index=False)
for name in ['analyze_seed_sensitivity_ppo_top8_20261120.py','plot_seed_frequency_efficiency.py','plot_seed_input_amounts.py','plot_seed_input_cost_saving_mean_sd_20261120.py']:
 code=(R/'scripts'/name).read_text(encoding='utf-8-sig').replace('seed_sensitivity_ppo_top8_20261120','seed_sensitivity_all_four_top8_20261129').replace('SAC','DQN')
 if name.startswith('analyze_'):
  code=code[code.index('colors ='):];code=code[:code.index('print(seed.groupby')]
 elif name=='plot_seed_frequency_efficiency.py':code=code[code.index('methods=['):]
 env=dict(__file__=str(R/'scripts'/name),__name__='__main__',seed=seed,expert=expert,methods=methods,sites=sites,out=out,data=data,np=np,pd=pd,plt=plt,Line2D=Line2D)
 exec(compile(code,name,'exec'),env);plt.close('all')
assert len(list(out.glob('*.png')))==9 and len(list(out.glob('*.pdf')))==9
audit=dict(status='PASS',png_figures=9,pdf_figures=9,selected_models=160,annual_rows=len(d),years='FQ 9 (exclude 2018); others 10 (2014-2023)',methods=methods,model_identity_matches_latest_selection=True,event_totals_match_annual=True,wp_et_checked_against_etcp_for_r3_a2c_dqn=True,no_training_or_simulation=True)
(out/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
(out/'说明.md').write_text('# 最新Top8九套种子对比图\n\nR3/PPO/A2C/DQN，每站每算法8种子；沿用原模板配色、五站顺序、散点与均值±1SD，Expert虚线。R3/DQN使用20261127按最终checkpoint多年产量排序选出的Top8，A2C使用20261128同口径Top8；PPO保持既有Top8及来源。不是每个种子重新挑中间checkpoint，也不包含天气辅助规则。\n\n每个点是种子多年均值，FQ排除异常2018、用9年，其余用2014—2023十年。WP_ET=产量/(10×ETCP)，R3/A2C/DQN核对现有ETCP回放；PPO及Expert沿用原模板来源，PPO原表WP_ET保留其既有舍入精度。PFP_N=产量/施氮量，不是氮回收效率；零施氮年份记缺失，图示有效种子数。事件数以正执行量日数统计，已核对新三算法日投入总和与年度表一致。\n\nscore=0.158Y−1.1I−0.79N。资源节约率沿用模板的水氮加权投入成本相对Expert节约百分比：100×[1−(1.1I+0.79N)/(1.1I_expert+0.79N_expert)]；不是水量与氮量直接相加。\n\n本图使用事后筛选队列，不能解释为未经筛选的训练稳定性或独立测试。源表与完整选种清单随图保存，原模板不变。',encoding='utf-8')
print(json.dumps(audit,ensure_ascii=False));print(out)
