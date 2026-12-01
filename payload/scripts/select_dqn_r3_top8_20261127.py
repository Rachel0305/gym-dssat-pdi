from pathlib import Path
import json,hashlib
import pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'results/dqn_r3_top8_20261127';O.mkdir(exist_ok=True)
ref=pd.read_csv(R/'results/seed_sensitivity_ppo_top8_dqn_20261126/annual_inputs.csv',keep_default_na=False)
ref=ref[ref.method.eq('Expert')][['site','year','yield_kg_ha','irrigation_mm','nitrogen_kg_ha']].drop_duplicates()
ref.columns=['site','year','expert_yield','expert_i','expert_n']
allrows=[];manifest=[]
for method in ['DQN','R3']:
 for site in ['YC','LC','FQ','SY','HL']:
  for seed in range(11):
   if method=='R3':folder='five_site_masked_r3' if seed<8 else 'five_site_masked_r3_add3_20261126';run=R/'experiments'/folder/'runs/r3'/site/str(seed);target=100080
   else:
    folder='five_site_masked_dqn_8seed_20261125' if seed<8 else 'five_site_masked_dqn_add3_20261126'
    if site=='HL' and seed<3:folder='hl_masked_dqn_3seed_20261124'
    run=R/'experiments'/folder/'runs'/site/str(seed);target=100000
   pointer=json.loads((run/'latest.json').read_text());assert pointer['step']==target
   dest=run/pointer['folder'];d=pd.read_csv(dest/'validation.csv');assert len(d)==10 and d.run_status.eq('ok').all() and set(d.year)==set(range(2014,2024))
   d=d.rename(columns={'final_grnwt':'yield_kg_ha','total_irrigation':'irrigation_mm','total_n':'nitrogen_kg_ha'})
   d=d[['year','yield_kg_ha','irrigation_mm','nitrogen_kg_ha']].assign(method=method,site=site,seed=seed,checkpoint=target)
   allrows.append(d)
   model=dest/'checkpoint.zip';manifest.append(dict(method=method,site=site,seed=seed,checkpoint=target,model_path=model.relative_to(R).as_posix(),sha256=hashlib.sha256(model.read_bytes()).hexdigest()))
d=pd.concat(allrows,ignore_index=True);d.to_csv(O/'all_110_final_policies_1100_seasons.csv',index=False)
d=d[~(d.site.eq('FQ')&d.year.eq(2018))].merge(ref,on=['site','year'],validate='many_to_one')
d['annual_expert_pass']=(d.yield_kg_ha>=d.expert_yield)&(d.irrigation_mm<=d.expert_i+1e-6)&(d.nitrogen_kg_ha<=d.expert_n+1e-6)
d['economic_score']=.158*d.yield_kg_ha-1.1*d.irrigation_mm-.79*d.nitrogen_kg_ha
g=d.groupby(['method','site','seed','checkpoint']);s=g[['yield_kg_ha','irrigation_mm','nitrogen_kg_ha','expert_yield','expert_i','expert_n','economic_score']].mean().join(g.year.nunique().rename('years')).join(g.annual_expert_pass.sum().rename('annual_pass_years')).reset_index()
s['yield_ratio']=s.yield_kg_ha/s.expert_yield
s['expert_pass']=(s.yield_ratio>=1)&(s.irrigation_mm<=s.expert_i+1e-6)&(s.nitrogen_kg_ha<=s.expert_n+1e-6)
group=s.groupby(['method','site'])
s['composite_score']=.5*group.yield_kg_ha.rank(pct=True)+.25*group.irrigation_mm.rank(pct=True,ascending=False)+.25*group.nitrogen_kg_ha.rank(pct=True,ascending=False)
s['yield_floor_75pct']=s.yield_kg_ha>=group.yield_kg_ha.transform('max')*.75
s=s.sort_values(['method','site','expert_pass','yield_floor_75pct','composite_score','yield_kg_ha','seed'],ascending=[True,True,False,False,False,False,True])
s['rank']=s.groupby(['method','site']).cumcount()+1;s['selected']=s['rank']<=8
s=s.merge(pd.DataFrame(manifest),on=['method','site','seed','checkpoint'],validate='one_to_one')
s.to_csv(O/'all_candidates_ranked.csv',index=False);s[s.selected].to_csv(O/'selected_top8.csv',index=False);s[~s.selected].to_csv(O/'excluded_three.csv',index=False)
d.merge(s[['method','site','seed','selected']],on=['method','site','seed']).to_csv(O/'annual_comparison.csv',index=False)
assert s[s.selected].groupby(['method','site']).size().eq(8).all()
lines=['# DQN/R3 Top8 筛选','使用每种算法每站11个种子的最终checkpoint，DQN100000/R3 100080。FQ排除2018，其余十年。先按多年均值Expert门槛排序，再优先保留组内最高均产75%以上；最后按产量/低灌溉/低施氮百分位50/25/25排序，同分按产量、seed排序。达标不足8时补入未达标候选，selected不代表达标。此为事后探索性队列，不用于无偏算法稳定性或泛化推断。历史PPO Top8包含不同训练域，尚未确认其原始完整排序脚本；本规则是明确记录的当前统一规则，不声称完全复刻PPO。中间checkpoint未参与本次种子筛选。','']
for (m,site),q in s.groupby(['method','site']):
 lines.append(f"{m} {site}: 入选seed {q[q.selected].seed.tolist()}；落选 {q[~q.selected].seed.tolist()}；入选Expert达标 {int(q[q.selected].expert_pass.sum())}/8")
(O/'筛选说明.md').write_text('\n\n'.join(lines),encoding='utf-8');print('\n'.join(lines[3:]))
