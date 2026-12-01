"""Reference-relative map of yield retention and water/nitrogen savings."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/section31_primary_reference_20261101'
h=pd.read_csv(OUT/'historical_100k_all_40_seeds.csv')
r=pd.read_csv(OUT/'frozen_primary_reference_means.csv').set_index('site')
sites=['SY','HL','LC','YC','FQ']
for c in ['grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha']:
 h['ref_'+c]=h.site.map(r[c])
h['yield_percent']=100*h.grain_yield_kg_ha/h.ref_grain_yield_kg_ha
h['water_saved_percent']=100*(1-h.total_irrigation_mm/h.ref_total_irrigation_mm)
h['nitrogen_saved_percent']=100*(1-h.total_n_kg_ha/h.ref_total_n_kg_ha)
h['checkpoint']=100000
yc=pd.read_csv(ROOT/'results/yc_original_seed0_7_intermediate_evaluation_20261101/seed_4_ckpt_75000_capture_v2/evaluation/observed_weather/historical/ppo_seed_4/annual_resource_metrics.csv')
assert len(yc)==10 and yc.year.nunique()==10
y75=100*yc.grain_yield_kg_ha.mean()/r.loc['YC','grain_yield_kg_ha']
w75=100*(1-yc.total_irrigation_mm.mean()/r.loc['YC','total_irrigation_mm'])
n75=100*(1-yc.total_n_kg_ha.mean()/r.loc['YC','total_n_kg_ha'])
yc75=pd.DataFrame([dict(policy_id='YC-H-s4-75K',site='YC',seed=4,checkpoint=75000,
                      yield_percent=y75,water_saved_percent=w75,nitrogen_saved_percent=n75,
                      gain=False,N3=True)])
yc5=pd.read_csv(ROOT/'results/yc_original_seed0_7_intermediate_evaluation_20261101/checkpoint_mean_metrics.csv')
yc5=yc5[(yc5.seed==5)&(yc5.checkpoint==25000)].iloc[0]
extra=pd.DataFrame([dict(policy_id='YC-H-s5-25K',site='YC',seed=5,checkpoint=25000,
 yield_percent=100*yc5.grain_yield_kg_ha/r.loc['YC','grain_yield_kg_ha'],
 water_saved_percent=100*(1-yc5.total_irrigation_mm/r.loc['YC','total_irrigation_mm']),
 nitrogen_saved_percent=100*(1-yc5.total_n_kg_ha/r.loc['YC','total_n_kg_ha']),gain=False,N3=False)])
all_policies=pd.concat([h,yc75,extra],ignore_index=True)
all_policies[['policy_id','site','seed','checkpoint','yield_percent','water_saved_percent','nitrogen_saved_percent','gain','N3']].to_csv(OUT/'reference_relative_all_policies_v5_meeting.csv',index=False)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':230})
fig,axes=plt.subplots(5,2,figsize=(10.5,13.5),sharex=True,sharey=True,constrained_layout=True)
for i,site in enumerate(sites):
 q=all_policies[all_policies.site==site]
 for j,col in enumerate(['water_saved_percent','nitrogen_saved_percent']):
  ax=axes[i,j]
  ax.axvline(95,color='#8a8a8a',ls=':',lw=1)
  ax.axvline(100,color='#222222',ls='--',lw=.8)
  ax.axhline(0,color='#222222',lw=.8)
  ax.scatter(q.yield_percent,q[col],s=67,c='#91bfc5',edgecolors='white',linewidths=.7,zorder=2,label='PPO policies' if i==0 and j==0 else None)
  selected=q[q.N3.fillna(False).astype(bool)]
  ax.scatter(selected.yield_percent,selected[col],s=175,facecolors='none',edgecolors='#16466b',linewidths=2,zorder=3,label='Highlighted policy cases' if i==0 and j==0 else None)
  gain=q[q.gain.fillna(False).astype(bool)]
  ax.scatter(gain.yield_percent,gain[col],s=175,marker='D',facecolors='none',edgecolors='#16466b',linewidths=1.8,zorder=4,label='Yield-gain screen' if i==0 and j==0 else None)
  e=q[(q.site=='YC')&(q.seed==5)&(q.checkpoint==25000)]
  if len(e):
   ax.scatter(e.yield_percent,e[col],s=175,marker='o',facecolors='none',edgecolors='#16466b',linewidths=1.8,zorder=5)
  ax.text(.02,.94,site,transform=ax.transAxes,va='top',fontweight='bold')
  ax.grid(alpha=.15)
  if i==0:ax.set_title(['A  Yield retained and irrigation saved','B  Yield retained and nitrogen saved'][j],fontsize=11)
  if i==4:ax.set_xlabel('Yield relative to site reference (%)')
  ax.set_ylabel(['Irrigation saved (%)','Nitrogen saved (%)'][j])
handles,labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False)
for ext in ['png','svg','pdf']:fig.savefig(OUT/f'figure_section31_reference_relative_advantage_v5_meeting.{ext}',bbox_inches='tight')
plt.close(fig)
print(f'YC seed4 75K: yield {y75:.1f}%, water saved {w75:.1f}%, N saved {n75:.1f}%')
print(OUT)
