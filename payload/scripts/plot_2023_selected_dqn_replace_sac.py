from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
root=ROOT/'results/five_site_selected_policy_comparison'
original=root/'case_year_panels_seven_scenarios_2023_yc_sac_final'
out=root/'case_year_panels_seven_scenarios_2023_dqn_20261126'
out.mkdir(exist_ok=True)
chosen=pd.read_csv(ROOT/'results/dqn_2023_case_selection_20261126/proposed_selected.csv')
audit=[]
for r in chosen.itertuples():
 old=pd.read_csv(original/f'{r.site}_2023_daily.csv',keep_default_na=False)
 path=ROOT/r.source/'tables'/f'{r.site}_2023_five_scenario_daily.csv'
 d=pd.read_csv(path,keep_default_na=False)
 d=d[d.scenario.eq('rl_candidate')].rename(columns={'scenario':'policy'})
 d['policy']='DQN'
 d=d[old.columns]
 combined=pd.concat([old[~old.policy.eq('SAC')],d],ignore_index=True)
 combined['date']=pd.to_datetime(combined.date,format='mixed')
 for col in combined.columns.difference(['date','policy']):combined[col]=pd.to_numeric(combined[col],errors='raise')
 assert combined.policy.nunique()==7 and 'SAC' not in set(combined.policy)
 rain=combined.groupby('date').rainfall_mm.agg(['min','max'])
 assert (rain['max']-rain['min']).le(.11).all()
 assert abs(d.irrigation_executed_mm.sum()-r.irrigation_mm)<.01
 assert abs(d.nitrogen_executed_kg_ha.sum()-r.nitrogen_kg_ha)<.01
 combined.to_csv(out/f'{r.site}_2023_daily.csv',index=False)
 audit.append(dict(site=r.site,method='DQN',seed=r.seed,step=r.checkpoint,source=str(path.relative_to(ROOT)),irrigation_events=int(d.irrigation_executed_mm.gt(0).sum()),nitrogen_events=int(d.nitrogen_executed_kg_ha.gt(0).sum()),yield_kg_ha=r.yield_kg_ha,expert_pass=r.expert_pass))
pd.DataFrame(audit).to_csv(out/'checkpoint_sources_and_events.csv',index=False)
code=(ROOT/'scripts/plot_current_case_year_panels.py').read_text(encoding='utf-8-sig').split('annual=root/')[0]
code=code.replace('root=Path("results/five_site_selected_policy_comparison")',f'root=Path({str(root)!r})')
code=code.replace('source=root/"sac_case_selection"',f'source=Path({str(out)!r})')
code=code.replace('out=root/"case_year_panels_no_dqn_null"','out=source')
code=code.replace('selected=pd.read_csv(source/"sac_selected.csv").set_index("site")',"selected=pd.DataFrame({'site':['FQ','HL','LC','SY','YC'],'year':[2023]*5}).set_index('site')")
code=code.replace('"SAC":"SAC"','"DQN":"DQN"')
code=code.replace('for site, record in selected.iterrows():',"labels={key:labels[key] for key in ('R3','PPO','A2C','DQN','official_extension_expert','recorded_farmer_template','dssat_auto_external_n')}\nfor site, record in selected.iterrows():")
exec(compile(code,'original_layout','exec'))
(out/'试验记录.md').write_text('以 case_year_panels_seven_scenarios_2023_yc_sac_final 为模板，仅将 SAC 替换为选定 DQN。其余六情景逐日数据保留。五站均为2023年，沿用原布局、配色与坐标。DQN来自已有确定性回放，无新增训练。候选及步数见 checkpoint_sources_and_events.csv。仅LC候选满足产量不低于Expert且水氮不超过Expert，其他候选属于节资与产量取舍展示。',encoding='utf-8')
print('DONE',out)
