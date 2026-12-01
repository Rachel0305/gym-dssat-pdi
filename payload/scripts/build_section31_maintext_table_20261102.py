"""Create a concise manuscript-body table for Results 3.1."""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/section31_primary_reference_20261101'
d=pd.read_csv(ROOT/'results/all_seed_diagnosis_075_20261029_attempt02/all_120_seed_diagnosis_with_model_registry.csv')
d=d[(d.regime=='historical')&d.site.isin(['SY','HL','LC','YC','FQ'])]
refs=pd.read_csv(OUT/'frozen_primary_reference_means.csv').set_index('site')
reference={'SY':'Expert','HL':'Expert','LC':'Farmer template','YC':'Expert','FQ':'Expert'}
rows=[]
for site in ['SY','HL','LC','YC','FQ']:
 q=d[d.site.eq(site)];r=refs.loc[site]
 fmt=lambda x,dig=1: '—' if pd.isna(x) else f'{x:.{dig}f}'
 rows.append({
  'site':site,'reference':reference[site],
  'yield_ref_kg_ha':r.grain_yield_kg_ha,'yield_ppo_mean':q.grain_yield_kg_ha.mean(),'yield_ppo_sd':q.grain_yield_kg_ha.std(ddof=1),
  'irrigation_ref_mm':r.total_irrigation_mm,'irrigation_ppo_mean':q.total_irrigation_mm.mean(),'irrigation_ppo_sd':q.total_irrigation_mm.std(ddof=1),
  'N_ref_kg_ha':r.total_n_kg_ha,'N_ppo_mean':q.total_n_kg_ha.mean(),'N_ppo_sd':q.total_n_kg_ha.std(ddof=1),
  'PFP_N_mean':q.PFP_N.mean(),'PFP_N_sd':q.PFP_N.std(ddof=1),'PFP_N_valid_n':q.PFP_N.count(),
  'WP_ET_mean':q.WP_ET_kg_m3.mean(),'WP_ET_sd':q.WP_ET_kg_m3.std(ddof=1),'WP_ET_valid_n':q.WP_ET_kg_m3.count(),
  'gain_n':int(q.gain.fillna(False).sum()),'N3_n':int(q.N3.fillna(False).sum())})
tab=pd.DataFrame(rows)
tab.to_csv(OUT/'section31_maintext_table_v1.csv',index=False)
lines=['# Results 3.1 正文表工作稿','',
       '**表1｜五站历史天气100K PPO管理表现与本站主参照。** PPO结果为8个独立训练seed的十年策略均值±seed间样本标准差；参照为本站冻结主参照的十年均值。','',
       '|站点|主参照|产量：参照；PPO均值±SD (kg/ha)|灌溉：参照；PPO均值±SD (mm)|施氮：参照；PPO均值±SD (kg N/ha)|PFP_N均值±SD (有效n)|WP_ET均值±SD (有效n)|增产/N3筛选数|',
       '|---|---|---:|---:|---:|---:|---:|---:|']
for r in tab.itertuples():
 lines.append(f'|{r.site}|{r.reference}|{fmt(r.yield_ref_kg_ha)}；{fmt(r.yield_ppo_mean)} ± {fmt(r.yield_ppo_sd)}|{fmt(r.irrigation_ref_mm)}；{fmt(r.irrigation_ppo_mean)} ± {fmt(r.irrigation_ppo_sd)}|{fmt(r.N_ref_kg_ha)}；{fmt(r.N_ppo_mean)} ± {fmt(r.N_ppo_sd)}|{fmt(r.PFP_N_mean,2)} ± {fmt(r.PFP_N_sd,2)} ({r.PFP_N_valid_n}/8)|{fmt(r.WP_ET_mean,3)} ± {fmt(r.WP_ET_sd,3)} ({r.WP_ET_valid_n}/8)|{r.gain_n}/8；{r.N3_n}/8|')
lines+=['','注：SY、HL、YC、FQ主参照为官方专家方案，LC为农户记录模板；主参照按两种实际管理方案中十年平均产量较高者确定。PFP_N在零施氮策略中无定义，故FQ为7个有效seed。冻结参照缺少同口径ETCP，WP_ET只列PPO值，不作参照优劣比较。“增产/N3筛选数”来自事后探索性规则，不是预注册成功率或部署认证。YC seed4的75K额外checkpoint不计入本表，另列于补充材料候选明细。','']
(OUT/'section31_maintext_table_v1.md').write_text('\n'.join(lines),encoding='utf-8')
print(OUT/'section31_maintext_table_v1.md')
