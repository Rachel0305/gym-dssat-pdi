"""Build manuscript-ready Results 3.1 summary and exploratory candidate tables."""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/section31_primary_reference_20261101'
allseed=pd.read_csv(ROOT/'results/all_seed_diagnosis_075_20261029_attempt02/all_120_seed_diagnosis_with_model_registry.csv')
allseed=allseed[(allseed.regime=='historical')&allseed.site.isin(['SY','HL','LC','YC','FQ'])].copy()
refs=pd.read_csv(OUT/'frozen_primary_reference_means.csv')
assert len(allseed)==40 and allseed.groupby('site').seed.nunique().eq(8).all()
sites=['SY','HL','LC','YC','FQ']
refname={'SY':'官方专家方案','HL':'官方专家方案','LC':'农户记录模板','YC':'官方专家方案','FQ':'官方专家方案'}
summary=[]
for site in sites:
 r=refs[refs.site.eq(site)].iloc[0];q=allseed[allseed.site.eq(site)]
 pfp=q.PFP_N.dropna();wp=q.WP_ET_kg_m3.dropna()
 for metric,base,vals,unit,nvalid in [
  ('产量 (kg/ha)',r.grain_yield_kg_ha,q.grain_yield_kg_ha,'kg/ha',len(q)),
  ('灌溉量 (mm)',r.total_irrigation_mm,q.total_irrigation_mm,'mm',len(q)),
  ('施氮量 (kg N/ha)',r.total_n_kg_ha,q.total_n_kg_ha,'kg N/ha',len(q)),
  ('PFP_N (kg grain/kg N)',r.PFP_N,pfp,'kg grain/kg N',len(pfp)),
  ('WP_ET (kg/m3)',np.nan,wp,'kg/m3',len(wp))]:
  summary.append(dict(site=site,reference=refname[site],metric=metric,reference_value=base,
                     ppo_mean=vals.mean(),ppo_sd=vals.std(ddof=1),ppo_valid_n=nvalid,ppo_total_n=8,unit=unit))
summary=pd.DataFrame(summary)
summary.to_csv(OUT/'section31_site_metric_summary_v2.csv',index=False)

chosen=allseed[allseed.gain.fillna(False)|allseed.N3.fillna(False)].copy()
chosen['checkpoint']=100000
chosen['screen_type']=np.where(chosen.gain.fillna(False)&chosen.N3.fillna(False),'增产筛选 + N3保产节资',np.where(chosen.gain.fillna(False),'增产筛选','N3保产节资筛选'))
yc=pd.read_csv(ROOT/'results/yc_original_seed0_7_intermediate_evaluation_20261101/seed_4_ckpt_75000_capture_v2/evaluation/observed_weather/historical/ppo_seed_4/annual_resource_metrics.csv')
assert len(yc)==10 and yc.year.nunique()==10
yc_row=dict(site='YC',regime='historical',seed=4,checkpoint=75000,grain_yield_kg_ha=yc.grain_yield_kg_ha.mean(),total_irrigation_mm=yc.total_irrigation_mm.mean(),total_n_kg_ha=yc.total_n_kg_ha.mean(),PFP_N=yc.PFP_N.mean(),WP_ET_kg_m3=yc.WP_ET_kg_m3.mean(),gain=False,N3=True,screen_type='N3保产节资筛选（75K探索性）')
chosen=pd.concat([chosen,pd.DataFrame([yc_row])],ignore_index=True)
chosen['policy_id']=chosen.apply(lambda x:f"{x.site}-H-seed{int(x.seed)}-{int(x.checkpoint//1000)}K",axis=1)
chosen['yield_rel_ref_pct']=chosen.apply(lambda x:100*x.grain_yield_kg_ha/refs.loc[refs.site.eq(x.site),'grain_yield_kg_ha'].iloc[0],axis=1)
cols=['policy_id','site','regime','seed','checkpoint','screen_type','grain_yield_kg_ha','yield_rel_ref_pct','total_irrigation_mm','total_n_kg_ha','PFP_N','WP_ET_kg_m3']
chosen[cols].sort_values(['site','checkpoint','seed']).to_csv(OUT/'section31_candidate_detail_v2.csv',index=False)

def f(x,d=1):return '—' if pd.isna(x) else f'{x:.{d}f}'
lines=['# Results 3.1 数值表工作稿 v2','',
       '## 表1 各站冻结主参照与历史组100K PPO表现','',
       'PPO汇总为8个训练seed的策略均值 ± seed间样本标准差；PFP_N、WP_ET同时给出有效seed数。主参照方案按冻结规则确定：专家方案与农户记录模板中选十年平均产量较高者；LC为农户记录模板，其余为专家方案。冻结主参照表无统一WP_ET，故该列不作参照差值。','',
       '|站点|主参照|指标|参照值|PPO 100K均值 ± SD|有效seed/8|','|---|---|---|---:|---:|---:|']
for r in summary.itertuples():
 base='—' if pd.isna(r.reference_value) else f(r.reference_value,2)
 lines.append(f'|{r.site}|{r.reference}|{r.metric}|{base}|{f(r.ppo_mean,2)} ± {f(r.ppo_sd,2)}|{r.ppo_valid_n}/{r.ppo_total_n}|')
lines += ['', '## 表2 事后探索性候选策略明细','',
          '候选类型依照已观察结果后的增产/N3规则标记，不是预注册的成功率或部署认证。YC seed4 75K为额外checkpoint，单列为探索性结果，不计入100K seed数。PFP_N或WP_ET若无效则留空；不将缺失值按零处理。','',
          '|策略|站点|路线|seed|checkpoint|筛选类型|产量 kg/ha|参照产量 %|灌溉 mm|施氮 kg N/ha|PFP_N|WP_ET|','|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|']
for r in chosen.sort_values(['site','checkpoint','seed']).itertuples():
 lines.append(f'|{r.policy_id}|{r.site}|H|{int(r.seed)}|{int(r.checkpoint)//1000}K|{r.screen_type}|{f(r.grain_yield_kg_ha,1)}|{f(r.yield_rel_ref_pct,1)}|{f(r.total_irrigation_mm,1)}|{f(r.total_n_kg_ha,1)}|{f(r.PFP_N,2)}|{f(r.WP_ET_kg_m3,3)}|')
lines += ['', '注：站点间绝对产量不作直接优劣比较；FQ历史组PFP_N仅7个有效seed。表内所有差异为描述性结果。', '']
(OUT/'section31_table_working_draft_v2.md').write_text('\n'.join(lines),encoding='utf-8')
print('summary_rows',len(summary),'candidate_rows',len(chosen))
print(OUT/'section31_table_working_draft_v2.md')
