from pathlib import Path
import ast
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1];old=R/'results/seed_sensitivity_ppo_top8_20261120';out=R/'results/seed_sensitivity_ppo_top8_dqn_20261126';out.mkdir(exist_ok=True)
B=R/'results/dqn_best_intermediate_5site_8seed_20261125'
chosen=pd.read_csv(B/'selected_checkpoints.csv');chosen.to_csv(out/'dqn_checkpoint_selection.csv',index=False)
# Load only the Summary.OUT matching helper, without running the annual plot script.
tree=ast.parse((R/'scripts/plot_annual_selected_dqn.py').read_text(encoding='utf-8-sig'))
ns={'R':R};exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='summary'],type_ignores=[]),'summary','exec'),ns)
source=pd.read_csv(R/'results/literature_ppo_sac_five_scenario/sac_8seed_comparison_annual_20261119.csv').assign(regime='')
top=pd.read_csv(R/'results/five_site_selected_policy_comparison/annual_site_panels_multiseed_expert_gray/seed_year_inputs.csv');top=top[top.method.eq('PPO Top 8')]
source=pd.concat([source[~source.method.isin(['PPO','SAC'])],top],ignore_index=True)
rows=[];events=[];audits=[]
for r in chosen.itertuples():
 dest=B/'DQN'/r.site/f'seed_{r.seed:02d}'
 s=pd.read_csv(dest/'tables/season_summary.csv',keep_default_na=False)
 for x in s[s.scenario.eq('rl_candidate')].itertuples():
  if r.site=='FQ' and x.year==2018:continue
  et,delta=ns['summary'](dest/'snapshots'/str(x.year)/'Summary.OUT',x.yield_kg_ha,x.irrigation_mm,x.nitrogen_kg_ha)
  rows.append(dict(site=r.site,method='DQN',regime='',seed=r.seed,year=x.year,yield_kg_ha=x.yield_kg_ha,irrigation_mm=x.irrigation_mm,nitrogen_kg_ha=x.nitrogen_kg_ha,WP_ET_kg_m3=x.yield_kg_ha/(10*et),PFP_N=x.yield_kg_ha/x.nitrogen_kg_ha if x.nitrogen_kg_ha>0 else np.nan))
  d=pd.read_csv(dest/'tables'/f'{r.site}_{x.year}_five_scenario_daily.csv',keep_default_na=False);d=d[d.scenario.eq('rl_candidate')]
  events.append(dict(site=r.site,method='DQN',regime='',seed=r.seed,year=x.year,irrigation_events=int(d.irrigation_executed_mm.gt(0).sum()),fertilization_events=int(d.nitrogen_executed_kg_ha.gt(0).sum())))
  audits.append(dict(site=r.site,seed=r.seed,year=x.year,ETCP_mm=et,match_difference=max(delta)))
d=pd.concat([source,pd.DataFrame(rows)],ignore_index=True)
d=d[~(d.site.eq('FQ')&d.year.eq(2018))].copy();d['regime']=d.regime.fillna('')
d['score']=.158*d.yield_kg_ha-1.1*d.irrigation_mm-.79*d.nitrogen_kg_ha
d['zero_n_years']=d.nitrogen_kg_ha.eq(0);d['zero_water_n_years']=d.zero_n_years&d.irrigation_mm.eq(0)
methods=['R3','PPO Top 8','A2C','DQN'];sites=['YC','LC','FQ','SY','HL'];metrics=['yield_kg_ha','score','irrigation_mm','nitrogen_kg_ha','WP_ET_kg_m3','PFP_N'];keys=['site','method','regime','seed']
d=d[d.method.isin(methods+['Expert'])];assert not d.duplicated(keys+['year']).any()
d.to_csv(out/'annual_inputs.csv',index=False)
g=d.groupby(keys,dropna=False);seed=g[metrics].mean().join(g[['zero_n_years','zero_water_n_years']].sum());seed['PFP_N_valid_years']=g.PFP_N.count();seed=seed.reset_index()
expert=seed[seed.method.eq('Expert')].set_index('site');seed=seed[seed.method.isin(methods)].copy()
assert seed.groupby(['site','method']).size().eq(8).all()
for m in ['yield_kg_ha','score']:seed[m+'_delta_expert']=seed[m]-seed.site.map(expert[m])
seed.to_csv(out/'seed_metrics.csv',index=False);expert.to_csv(out/'expert_reference.csv')
annual=pd.read_csv(old/'event_counts_annual.csv',keep_default_na=False);annual=annual[~annual.method.eq('SAC')]
annual=pd.concat([annual,pd.DataFrame(events)],ignore_index=True);annual=annual[~(annual.site.eq('FQ')&annual.year.eq(2018))];annual.to_csv(out/'event_counts_annual.csv',index=False)
data=pd.concat([seed,expert.reset_index()],ignore_index=True).merge(annual.groupby(keys)[['irrigation_events','fertilization_events']].mean().reset_index(),on=keys,validate='one_to_one')
data.to_csv(out/'frequency_efficiency_by_seed.csv',index=False)
cost=data.copy();cost['water_cost']=1.1*cost.irrigation_mm;cost['nitrogen_cost']=.79*cost.nitrogen_kg_ha;cost['input_cost']=cost.water_cost+cost.nitrogen_cost
cost.to_csv(out/'input_cost_by_seed.csv',index=False);cost.groupby(['site','method']).mean(numeric_only=True).reset_index().to_csv(out/'input_cost_by_site.csv',index=False)
pd.DataFrame(audits).to_csv(out/'etcp_audit.csv',index=False)
scripts=['analyze_seed_sensitivity_ppo_top8_20261120.py','plot_seed_frequency_efficiency.py','plot_seed_input_amounts.py','plot_seed_input_cost_mean_sd_20261120.py','plot_seed_input_cost_saving_mean_sd_20261120.py','plot_smaa_topsis_priority_scenarios.py','smaa_topsis_weight_only_pilot.py']
for name in scripts:
 code=(R/'scripts'/name).read_text(encoding='utf-8-sig').replace('seed_sensitivity_ppo_top8_20261120','seed_sensitivity_ppo_top8_dqn_20261126').replace('SAC','DQN')
 if name.startswith('analyze_'):
  code=code[code.index('colors ='):];env={'seed':seed,'expert':expert,'methods':methods,'sites':sites,'out':out,'np':np}
 elif name=='plot_seed_frequency_efficiency.py':
  code=code[code.index('methods=['):];env={'data':data,'out':out,'np':np,'pd':pd}
 else:env={'__file__':str(R/'scripts'/name),'__name__':'__main__'}
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.lines import Line2D
 env.update(plt=plt,Line2D=Line2D)
 exec(compile(code,name,'exec'),env)
 plt.close('all')
(out/'说明.md').write_text('SAC替换为DQN，每站8种子，每种子按2014/2018平均经济收益选择中间checkpoint；属于事后筛选队列，不是最终checkpoint稳定性。FQ全算法统一排除2018，使用相同9年，其余站10年。每个点为种子多年均值，误差棒为种子间1SD。其他算法保留原来源。DQN效率来自匹配Summary.OUT ETCP；零氮PFP_N留空。原目录所有11张图（含后追加图）均更新，PNG和PDF。',encoding='utf-8')
print('DONE',out)
