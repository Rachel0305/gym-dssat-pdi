"""Plot the verified 100K historical cohort against each site's frozen primary reference."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/section31_primary_reference_20261101'
OUT.mkdir(exist_ok=True)
SITES=['SY','HL','LC','YC','FQ']
hist=pd.read_csv(ROOT/'results/all_seed_diagnosis_075_20261029_attempt02/all_120_seed_diagnosis_with_model_registry.csv')
hist=hist[(hist.regime=='historical')&hist.site.isin(SITES)].copy()
assert len(hist)==40 and hist.groupby('site').seed.nunique().eq(8).all()
hist['policy_id']=hist.site+'-H-s'+hist.seed.astype(str)+'-100K'
ref=pd.read_csv(ROOT/'results/multisite_ppo_positioning_139_20261101/baseline_reference_means.csv')
annual=pd.read_csv(ROOT/'results/three_route_results_126_20261027/reference_annual_50.csv')
for r in ref.itertuples():
 q=annual[(annual.site==r.site)&(annual.scenario==r.scenario)]
 assert len(q)==10 and set(q.year)==set(range(2014,2024))
 for col in ['grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha']:
  assert abs(q[col].mean()-getattr(r,col))<1e-6,(r.site,col)
hist.to_csv(OUT/'historical_100k_all_40_seeds.csv',index=False)
ref.to_csv(OUT/'frozen_primary_reference_means.csv',index=False)

plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':220})
fig,axes=plt.subplots(5,2,figsize=(11.5,14),constrained_layout=True)
for i,site in enumerate(SITES):
 h=hist[hist.site==site]; r=ref[ref.site==site].iloc[0]
 for j,col in enumerate(['total_irrigation_mm','total_n_kg_ha']):
  ax=axes[i,j]
  ax.scatter(h[col],h.grain_yield_kg_ha,s=44,c='#29818d',alpha=.75,edgecolors='white',linewidths=.7,label='PPO, all 8 seeds' if i==0 and j==0 else None)
  selected=h[h.N3.fillna(False).astype(bool)]
  ax.scatter(selected[col],selected.grain_yield_kg_ha,s=110,facecolors='none',edgecolors='#063d52',linewidths=1.4,label='Exploratory screen' if i==0 and j==0 else None)
  ax.scatter(r[col],r.grain_yield_kg_ha,s=130,marker='*',c='#c65b47',edgecolors='black',linewidths=.4,label='Frozen primary reference' if i==0 and j==0 else None,zorder=5)
  ax.text(.02,.96,site,transform=ax.transAxes,va='top',fontweight='bold')
  ax.grid(alpha=.2)
  if i==0:ax.set_title(['A  Yield and irrigation','B  Yield and nitrogen'][j],fontsize=12)
  if i==4:ax.set_xlabel(['Irrigation (mm)','Nitrogen (kg N ha$^{-1}$)'][j])
  ax.set_ylabel('Yield (kg ha$^{-1}$)')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
for ext in ['png','svg','pdf']:fig.savefig(OUT/f'figure_section31_yield_water_nitrogen.{ext}',bbox_inches='tight')
plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(10,4.5),constrained_layout=True)
for i,site in enumerate(SITES):
 h=hist[hist.site==site]
 for j,col in enumerate(['PFP_N','WP_ET_kg_m3']):
  vals=h[col].dropna().to_numpy()
  axes[j].scatter(np.full(len(vals),i)+np.linspace(-.15,.15,len(vals)),vals,c='#29818d',s=36,alpha=.75)
 r=ref[ref.site==site].iloc[0]
 axes[0].scatter(i,r.PFP_N,c='#c65b47',marker='*',s=140,edgecolors='black',linewidths=.4,zorder=5)
for j,ax in enumerate(axes):
 ax.set_xticks(range(5),SITES)
 ax.set_ylabel(['PFP$_N$ (kg grain kg$^{-1}$ N)','WP$_{ET}$ (kg m$^{-3}$)'][j])
 ax.set_title(['C  Nitrogen productivity','D  PPO water productivity'][j])
 ax.grid(axis='y',alpha=.2)
for ext in ['png','svg','pdf']:fig.savefig(OUT/f'figure_section31_productivity.{ext}',bbox_inches='tight')
plt.close(fig)
(OUT/'figure_notes_zh.md').write_text('''# Results 3.1 图注工作稿\n\n图1：五站历史天气100K PPO的产量—灌溉及产量—施氮组合。每个青色点为一个独立训练seed的2014—2023年十年均值；空心圈表示事后探索性N3筛选；红色星形为各站冻结主参照。SY、HL、YC、FQ的主参照为官方专家方案，LC为农户记录模板。同一策略在两个面板中保持相同的site和seed ID。\n\n图2：PFP_N与WP_ET。PFP_N比较PPO与冻结主参照；WP_ET只展示有精确ETCP的PPO策略，冻结主参照表没有同口径WP_ET，故不画基线星形。PFP_N在无施氮策略中无定义，不作零值填充。\n\n这些图覆盖固定100K的40个历史组策略，不含YC新增seed8—15或早期checkpoint。四基线合图尚需解决FQ 2018旧五情景文件与冻结126参照的冲突。\n''',encoding='utf-8')
(OUT/'provenance.json').write_text(json.dumps({'ppo_source':'results/all_seed_diagnosis_075_20261029_attempt02/all_120_seed_diagnosis_with_model_registry.csv','reference_source':'results/three_route_results_126_20261027/reference_annual_50.csv','reference_means':'results/multisite_ppo_positioning_139_20261101/baseline_reference_means.csv','n_ppo':40,'training_checkpoint':100000,'years':'2014-2023','screen':'post-hoc N3','four_baseline_status':'FQ 2018 source discrepancy; not combined'},indent=2),encoding='utf-8')
print(OUT)
