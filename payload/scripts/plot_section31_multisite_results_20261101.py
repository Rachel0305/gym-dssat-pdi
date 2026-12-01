"""Results 3.1 multisite PPO figures from archived project tables only."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/section31_multisite_results_20261101'; OUT.mkdir(exist_ok=True)
src=ROOT/'results/all_seed_diagnosis_075_20261029_attempt02/all_120_seed_diagnosis_with_model_registry.csv'
df=pd.read_csv(src)
df=df[(df.regime=='historical') & (df.site.isin(['SY','HL','LC','YC','FQ']))].copy(); df['source']='archived_historical_seed0_7'
new=pd.read_csv(ROOT/'2V02/results/yc_historical_seed8_15_20261101/resource_metrics/seed_mean_metrics.csv')
new['site']='YC'; new['source']='yc_seed8_15'
keep=['site','seed','grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha','PFP_N','WP_ET_kg_m3','source']
plotdf=pd.concat([df[keep],new[keep]],ignore_index=True); plotdf.to_csv(OUT/'section31_source_data.csv',index=False)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
fig,ax=plt.subplots(1,3,figsize=(15,4.8),constrained_layout=True); sites=['SY','HL','LC','YC','FQ']; x=np.arange(5)
for i,s in enumerate(sites):
 q=df[df.site==s].grain_yield_kg_ha
 ax[0].boxplot(q,positions=[i],widths=.45,showfliers=False,patch_artist=True,boxprops={'facecolor':'#d9e6f2'},medianprops={'color':'#1f4e79','linewidth':1.8})
 ax[0].scatter(np.full(len(q),i)+np.linspace(-.12,.12,len(q)),q,s=20,color='#1f4e79',alpha=.7)
 if s=='YC': ax[0].scatter(np.full(len(new),i)+.16,new.grain_yield_kg_ha,s=24,color='#c44e52',alpha=.8,label='YC seeds 8–15')
ax[0].set(xticks=x,xticklabels=sites,ylabel='10-year mean yield (kg ha$^{-1}$)',title='A  Yield distribution across training seeds'); ax[0].legend(frameon=False,fontsize=8)
for s,g in plotdf.groupby('site'):
 h=g[g.source=='archived_historical_seed0_7']; ax[1].scatter(h.total_irrigation_mm,h.grain_yield_kg_ha,label=s,s=35,alpha=.65)
 if s=='YC': ax[1].scatter(new.total_irrigation_mm,new.grain_yield_kg_ha,s=28,color='#c44e52',marker='x',label='YC seeds 8–15')
ax[1].set(xlabel='Irrigation (mm)',ylabel='10-year mean yield (kg ha$^{-1}$)',title='B  Yield–water trade-off'); ax[1].legend(frameon=False,fontsize=8,ncol=2)
for s,g in plotdf.groupby('site'):
 h=g[g.source=='archived_historical_seed0_7'].dropna(subset=['PFP_N','WP_ET_kg_m3']); ax[2].scatter(h.PFP_N,h.WP_ET_kg_m3,label=s,s=35,alpha=.65)
 if s=='YC':
  z=new.dropna(subset=['PFP_N','WP_ET_kg_m3']); ax[2].scatter(z.PFP_N,z.WP_ET_kg_m3,s=28,color='#c44e52',marker='x',label='YC seeds 8–15')
ax[2].set(xlabel='PFP$_N$ (kg grain kg$^{-1}$ N)',ylabel='WP$_{ET}$ (kg m$^{-3}$)',title='C  Nitrogen–water productivity trade-off'); ax[2].legend(frameon=False,fontsize=8,ncol=2)
for ext in ['png','svg','pdf']: fig.savefig(OUT/f'figure_section31_multisite.{ext}',bbox_inches='tight')
plt.close(fig)
plotdf.groupby(['site','source']).agg(n=('seed','count'),yield_mean=('grain_yield_kg_ha','mean'),yield_sd=('grain_yield_kg_ha','std'),irrigation_mean=('total_irrigation_mm','mean'),n_mean=('total_n_kg_ha','mean'),pfp_mean=('PFP_N','mean'),wp_mean=('WP_ET_kg_m3','mean')).reset_index().to_csv(OUT/'section31_summary.csv',index=False)
print(OUT)
