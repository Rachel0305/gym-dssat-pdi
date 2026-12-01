from pathlib import Path
import pandas as pd
r=Path('results');old=r/'dqn_r3_top8_20261127';out=r/'dqn_r3_top8_yield_aligned_20261127';out.mkdir(exist_ok=True)
d=pd.read_csv(old/'all_candidates_ranked.csv')
d=d.drop(columns=['rank','selected'])
d=d.sort_values(['method','site','yield_kg_ha','seed'],ascending=[True,True,False,True])
d['rank']=d.groupby(['method','site']).cumcount()+1;d['selected']=d['rank']<=8
for label,q in [('all_candidates_ranked',d),('selected_top8',d[d.selected]),('excluded_three',d[~d.selected])]:q.to_csv(out/(label+'.csv'),index=False)
(out/'筛选说明.md').write_text('PPO原说明来源：results/ppo_manuscript_tables_figures/tables_and_caption.md，Table 2后说明：eight policies per site selected post hoc using yield on the same 2014–2023 evaluation years。现按多年均产降序选每站8seed，同产量按seed编号。DQN100000/R3 100080最终checkpoint；FQ排除异常2018，其他十年。沿用前次可比年份数据，因此产量排序原则对齐PPO，FQ年份处理仍须注明不同。Expert门槛仅报告不参与排序，50/25/25不参与排序。旧dqn_r3_top8_20261127名单由自定规则生成，后续应使用本目录。PPO原始生成脚本尚未定位，但原始文字选择规则已确认。',encoding='utf-8')
for (m,s),g in d.groupby(['method','site']):print(m,s,'selected',g[g.selected].seed.tolist(),'excluded',g[~g.selected].seed.tolist())
