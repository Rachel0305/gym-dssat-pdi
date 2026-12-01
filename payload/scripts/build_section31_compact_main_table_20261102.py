"""Build a compact main-text table, one row per site."""
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/section31_primary_reference_20261101'
d=pd.read_csv(ROOT/'results/all_seed_diagnosis_075_20261029_attempt02/all_120_seed_diagnosis_with_model_registry.csv')
d=d[(d.regime=='historical')&d.site.isin(['SY','HL','LC','YC','FQ'])]
r=pd.read_csv(OUT/'frozen_primary_reference_means.csv').set_index('site')
refs={'SY':'Expert','HL':'Expert','LC':'Farmer template','YC':'Expert','FQ':'Expert'}
rows=[]
for site in ['SY','HL','LC','YC','FQ']:
 q=d[d.site.eq(site)];b=r.loc[site]
 rows.append({'site':site,'reference':refs[site],
  'yield_ppo_mean':q.grain_yield_kg_ha.mean(),'yield_ppo_sd':q.grain_yield_kg_ha.std(ddof=1),'yield_delta':q.grain_yield_kg_ha.mean()-b.grain_yield_kg_ha,
  'irrigation_ppo_mean':q.total_irrigation_mm.mean(),'irrigation_ppo_sd':q.total_irrigation_mm.std(ddof=1),'irrigation_delta':q.total_irrigation_mm.mean()-b.total_irrigation_mm,
  'N_ppo_mean':q.total_n_kg_ha.mean(),'N_ppo_sd':q.total_n_kg_ha.std(ddof=1),'N_delta':q.total_n_kg_ha.mean()-b.total_n_kg_ha,
  'PFP_N_mean':q.PFP_N.mean(),'PFP_N_sd':q.PFP_N.std(ddof=1),'PFP_N_n':q.PFP_N.count(),
  'WP_ET_mean':q.WP_ET_kg_m3.mean(),'WP_ET_sd':q.WP_ET_kg_m3.std(ddof=1),'WP_ET_n':q.WP_ET_kg_m3.count()})
tab=pd.DataFrame(rows);tab.to_csv(OUT/'section31_compact_main_table_v2.csv',index=False)
def f(x,d=1):return '—' if pd.isna(x) else f'{x:.{d}f}'
lines=['# Results 3.1 正文表（精简版）','',
       '**表1｜历史天气100K PPO与本站主参照的十年管理表现。** PPO列为8个seed的策略均值±seed间标准差；括号内Δ为PPO均值减参照值。','',
       '|站点（参照）|产量 kg/ha|灌溉 mm|施氮 kg N/ha|PFP_N kg grain/kg N|WP_ET kg/m³|','|---|---:|---:|---:|---:|---:|']
for z in tab.itertuples():
 lines.append(f'|{z.site} ({z.reference})|{f(z.yield_ppo_mean)} ± {f(z.yield_ppo_sd)} (Δ {f(z.yield_delta)})|{f(z.irrigation_ppo_mean)} ± {f(z.irrigation_ppo_sd)} (Δ {f(z.irrigation_delta)})|{f(z.N_ppo_mean)} ± {f(z.N_ppo_sd)} (Δ {f(z.N_delta)})|{f(z.PFP_N_mean,2)} ± {f(z.PFP_N_sd,2)} (n={z.PFP_N_n})|{f(z.WP_ET_mean,3)} ± {f(z.WP_ET_sd,3)} (n={z.WP_ET_n})|')
lines+=['','注：SY、HL、YC、FQ参照为专家方案，LC参照为农户记录模板。PFP_N在零施氮策略中无定义，FQ为7个有效seed。WP_ET未提供统一口径的参照值，因此只列PPO结果。筛选数量及逐个候选策略见补充表；筛选规则为事后探索性。','']
(OUT/'section31_maintext_table_compact_v2.md').write_text('\n'.join(lines),encoding='utf-8')
print(OUT/'section31_maintext_table_compact_v2.md')
