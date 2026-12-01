from pathlib import Path
import pandas as pd
import json,hashlib
R=Path(__file__).resolve().parents[1];O=R/'results/a2c_top8_yield_aligned_20261128';O.mkdir(exist_ok=True)
frames=[];manifest=[]
for site in ['YC','LC','FQ','SY','HL']:
 for seed in [*range(8),9,10,11]:
  folder='five_site_masked_a2c_8seed' if seed<8 else 'five_site_masked_a2c_add3_20261127'
  run=R/'experiments'/folder/'runs'/site/str(seed)
  p=json.loads((run/'latest.json').read_text());assert p['step']==100080
  dest=run/p['folder'];d=pd.read_csv(dest/'validation.csv')
  assert len(d)==10 and set(d.year)==set(range(2014,2024)) and d.run_status.eq('ok').all()
  d=d.rename(columns={'final_grnwt':'yield_kg_ha','total_irrigation':'irrigation_mm','total_n':'nitrogen_kg_ha'})
  frames.append(d[['year','yield_kg_ha','irrigation_mm','nitrogen_kg_ha']].assign(method='A2C',site=site,seed=seed,checkpoint=100080))
  model=dest/'checkpoint.zip';manifest.append(dict(site=site,seed=seed,model_path=model.relative_to(R).as_posix(),sha256=hashlib.sha256(model.read_bytes()).hexdigest()))
d=pd.concat(frames,ignore_index=True);d.to_csv(O/'all_55_policies_550_seasons.csv',index=False)
q=d[~(d.site.eq('FQ')&d.year.eq(2018))].copy();q['economic_score']=.158*q.yield_kg_ha-1.1*q.irrigation_mm-.79*q.nitrogen_kg_ha
s=q.groupby(['method','site','seed','checkpoint']).agg(yield_kg_ha=('yield_kg_ha','mean'),irrigation_mm=('irrigation_mm','mean'),nitrogen_kg_ha=('nitrogen_kg_ha','mean'),economic_score=('economic_score','mean'),years=('year','nunique')).reset_index()
s=s.sort_values(['site','yield_kg_ha','seed'],ascending=[True,False,True]);s['rank']=s.groupby('site').cumcount()+1;s['selected']=s['rank']<=8
s=s.merge(pd.DataFrame(manifest),on=['site','seed'],validate='one_to_one')
for label,t in [('all_candidates_ranked',s),('selected_top8',s[s.selected]),('excluded_three',s[~s.selected])]:t.to_csv(O/(label+'.csv'),index=False)
assert len(s)==55 and s[s.selected].groupby('site').size().eq(8).all()
lines=['# A2C Top8','与DQN/R3产量排序口径相同：最终100080步checkpoint；每站正式seed0-7、9-11共11个，YC历史暂停seed8不计入。多年平均产量降序，完全同产量按seed升序；FQ排除异常2018，其余2014-2023十年。资源、经济得分仅报告，不参与排序。每站取8个；事后选择不等同独立测试或Expert达标。未筛选中间checkpoint。原PPO规则文字来源results/ppo_manuscript_tables_figures/tables_and_caption.md第24行。']
for site,g in s.groupby('site'):
 line=f'{site}: selected {g[g.selected].seed.tolist()}; excluded {g[~g.selected].seed.tolist()}';lines.append(line);print(line)
(O/'筛选说明.md').write_text('\n\n'.join(lines),encoding='utf-8')
