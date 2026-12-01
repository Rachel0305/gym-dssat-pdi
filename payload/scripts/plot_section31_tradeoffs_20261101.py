"""Results 3.1: full historical 100K seed cohort and four fixed baselines."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/section31_tradeoffs_20261101'
OUT.mkdir(exist_ok=True)
SITES=['SY','HL','LC','YC','FQ']
SCENARIOS=['null','recorded_farmer_template','dssat_auto_external_n','official_extension_expert']
LABEL={'null':'No management','recorded_farmer_template':'Farmer','dssat_auto_external_n':'DSSAT auto + N','official_extension_expert':'Expert'}
COLOR={'null':'#777777','recorded_farmer_template':'#c45a58','dssat_auto_external_n':'#d39b16','official_extension_expert':'#7555a8'}
SHAPE={'null':'s','recorded_farmer_template':'D','dssat_auto_external_n':'^','official_extension_expert':'P'}
SOURCES={
 'SY':'benchmark_results/046_06_sya_originIC_046_10_sya_originIC_expanded_action_maskableppo_auto_nstd050_minimal_five_scenario_daily_ckpt100000/tables/046_06_sya_five_scenario_season_summary.csv',
 'HL':'benchmark_results/054_03_hla_lowIC_054_00_hla_lowIC_expanded_action_maskableppo_auto_nstd050_minimal_five_scenario_figures_ckpt100000/tables/054_03_hla_five_scenario_season_summary.csv',
 'LC':'benchmark_results/053_03_lca_lowIC_053_00_lca_lowIC_expanded_action_maskableppo_auto_nstd050_minimal_five_scenario_figures_ckpt100000/tables/053_03_lca_five_scenario_season_summary.csv',
 'YC':'benchmark_results/055_03_yca_lowIC_055_00_yca_lowIC_expanded_action_maskableppo_auto_nstd050_minimal_five_scenario_figures_ckpt100000/tables/055_03_yca_five_scenario_season_summary.csv',
 'FQ':'benchmark_results/051_03_fqa_originIC_051_00_fqa_originIC_expanded_action_maskableppo_auto_nstd050_minimal_five_scenario_figures_ckpt100000/tables/051_03_fqa_five_scenario_season_summary.csv',
}
reference=pd.read_csv(ROOT/'results/multisite_ppo_positioning_139_20261101/baseline_reference_means.csv')
frames=[]
for site,path in SOURCES.items():
 q=pd.read_csv(ROOT/path,keep_default_na=False)
 q=q[q.scenario.isin(SCENARIOS)].copy()
 q['site']=site
 assert len(q)==40 and q.groupby('scenario').year.nunique().eq(10).all(),site
 q=q.rename(columns={'final_grain_kg_ha':'grain_yield_kg_ha','irrigation_mm':'total_irrigation_mm','nitrogen_kg_ha':'total_n_kg_ha','actual_irrigation_mm':'total_irrigation_mm','actual_nitrogen_kg_ha':'total_n_kg_ha'})
 frames.append(q)
baselines=pd.concat(frames,ignore_index=True)
for row in reference.itertuples():
 q=baselines[(baselines.site==row.site)&(baselines.scenario==row.scenario)]
 for col in ['grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha']:
  if abs(q[col].mean()-getattr(row,col))>1.0:
   raise RuntimeError(f'Baseline source mismatch: {row.site} {row.scenario} {col}: {q[col].mean()} vs {getattr(row,col)}')
means=baselines.groupby(['site','scenario'],as_index=False)[['grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha','PFP_N_kg_kg','WP_ET_kg_m3']].mean().rename(columns={'PFP_N_kg_kg':'PFP_N','WP_ET_kg_m3':'WP_ET'})
hist=pd.read_csv(ROOT/'results/all_seed_diagnosis_075_20261029_attempt02/all_120_seed_diagnosis_with_model_registry.csv')
hist=hist[(hist.regime=='historical')&hist.site.isin(SITES)].copy()
assert len(hist)==40 and hist.groupby('site').seed.nunique().eq(8).all()
hist=hist[['site','seed','grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha','PFP_N','WP_ET_kg_m3','N3','model_candidates']].rename(columns={'WP_ET_kg_m3':'WP_ET'})
hist['checkpoint']=100000
hist['policy_id']=hist.site+'-H-s'+hist.seed.astype(str)+'-100K'
means.to_csv(OUT/'four_baseline_means.csv',index=False)
hist.to_csv(OUT/'historical_100k_all_seeds.csv',index=False)

plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':220})
fig,axes=plt.subplots(5,2,figsize=(12,15),constrained_layout=True)
for i,site in enumerate(SITES):
 b=means[means.site==site]; h=hist[hist.site==site]
 for j,col in enumerate(['total_irrigation_mm','total_n_kg_ha']):
  ax=axes[i,j]
  ax.scatter(h[col],h.grain_yield_kg_ha,s=30,c='#287d8e',alpha=.70,edgecolors='white',linewidths=.5,zorder=3,label='PPO: all 8 seeds' if i==0 and j==0 else None)
  screened=h[h.N3.fillna(False).astype(bool)]
  ax.scatter(screened[col],screened.grain_yield_kg_ha,s=95,facecolors='none',edgecolors='#073b4c',linewidths=1.3,zorder=4,label='Exploratory N3 screen' if i==0 and j==0 else None)
  for scenario in SCENARIOS:
   z=b[b.scenario==scenario].iloc[0]
   ax.scatter(z[col],z.grain_yield_kg_ha,s=78,c=COLOR[scenario],marker=SHAPE[scenario],edgecolors='black',linewidths=.45,zorder=5,label=LABEL[scenario] if i==0 and j==0 else None)
  ax.grid(alpha=.18)
  ax.text(.02,.97,site,transform=ax.transAxes,ha='left',va='top',fontweight='bold')
  if i==0:ax.set_title(['A  Yield vs irrigation','B  Yield vs nitrogen'][j],fontsize=12)
  if i==4:ax.set_xlabel(['Irrigation (mm)','Nitrogen (kg N ha$^{-1}$)'][j])
  ax.set_ylabel('Yield (kg ha$^{-1}$)')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
for ext in ['png','svg','pdf']:fig.savefig(OUT/f'figure_section31_yield_resource_tradeoffs.{ext}',bbox_inches='tight')
plt.close(fig)

fig,axes=plt.subplots(2,5,figsize=(15,6.5),constrained_layout=True)
for j,site in enumerate(SITES):
 b=means[means.site==site]; h=hist[hist.site==site]
 for i,(col,lab) in enumerate([('PFP_N','PFP$_N$ (kg grain kg$^{-1}$ N)'),('WP_ET','WP$_{ET}$ (kg m$^{-3}$)')]):
  ax=axes[i,j]
  valid=h[col].dropna()
  ax.scatter(np.linspace(-.13,.13,len(valid)),valid,s=31,c='#287d8e',alpha=.73,label='PPO' if j==0 and i==0 else None)
  for k,scenario in enumerate(SCENARIOS):
   v=b[b.scenario==scenario][col].iloc[0]
   if pd.notna(v):ax.scatter(k+1,v,s=70,c=COLOR[scenario],marker=SHAPE[scenario],edgecolors='black',linewidths=.4,label=LABEL[scenario] if j==0 and i==0 else None)
  ax.set_xticks(range(5),['PPO','Null','Farmer','Auto','Expert'],rotation=45,ha='right')
  ax.set_title(site,fontweight='bold')
  if j==0:ax.set_ylabel(lab)
  ax.grid(axis='y',alpha=.18)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=5,frameon=False)
for ext in ['png','svg','pdf']:fig.savefig(OUT/f'figure_section31_resource_productivity.{ext}',bbox_inches='tight')
plt.close(fig)

(OUT/'provenance.json').write_text(json.dumps({'historical_seed_source':'results/all_seed_diagnosis_075_20261029_attempt02/all_120_seed_diagnosis_with_model_registry.csv','baseline_sources':SOURCES,'reference_check':'same reference mean within 1 unit for yield, irrigation, N','screen':'N3 post-hoc flag; not preregistered','checkpoint':100000,'years':'2014-2023'},indent=2),encoding='utf-8')
print('OUTPUT',OUT)
