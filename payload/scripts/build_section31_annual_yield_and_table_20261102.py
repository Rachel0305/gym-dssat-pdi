"""Build supplementary annual yield-difference plot and 3.1 numeric summary table."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/section31_primary_reference_20261101'
SEEDS=ROOT/'results/all_seed_diagnosis_075_20261029_attempt02/all_120_seed_diagnosis_with_model_registry.csv'
POL=ROOT/'results/benefit_reliability_066_20261019/primary_policy_table_80.csv'
allp=pd.read_csv(SEEDS);allp=allp[(allp.regime=='historical')&allp.site.isin(['SY','HL','LC','YC','FQ'])].copy()
assert len(allp)==40 and allp.groupby('site').seed.nunique().eq(8).all()
refs=pd.read_csv(OUT/'frozen_primary_reference_means.csv').set_index('site')
records=pd.read_csv(POL);records=records[(records.regime=='historical')&records.site.isin(refs.index)]
sites=['SY','HL','LC','YC','FQ'];years=list(range(2014,2024))
annual=[]
for site in sites:
 refrow=records[(records.site==site)&(records.seed==0)].iloc[0]
 path=ROOT/'2V02'/'deliverables'/site/'historical'/f"seed_{int(refrow.seed):02d}"/'tables'/'yearly_metrics.csv'
 qref=pd.read_csv(path,keep_default_na=False);qref=qref[qref.scenario.eq(refrow.reference_scenario)].copy()
 qref['year']=pd.to_numeric(qref.year,errors='raise').astype(int)
 assert len(qref)==10 and set(qref.year)==set(years),(site,'reference')
 yref=pd.to_numeric(qref.grain_yield_kg_ha,errors='raise').set_axis(qref.year)
 for seed in range(8):
  p=ROOT/'2V02'/'deliverables'/site/'historical'/f'seed_{seed:02d}'/'tables'/'yearly_metrics.csv'
  d=pd.read_csv(p,keep_default_na=False);d=d[d.scenario.eq(f'ppo_seed_{seed}')].copy()
  d['year']=pd.to_numeric(d.year,errors='raise').astype(int)
  assert len(d)==10 and set(d.year)==set(years),(site,seed)
  d['yield_difference_kg_ha']=pd.to_numeric(d.grain_yield_kg_ha,errors='raise')-d.year.map(yref)
  d['site']=site;d['seed']=seed;annual.append(d[['site','seed','year','yield_difference_kg_ha']])
annual=pd.concat(annual,ignore_index=True)
annual.to_csv(OUT/'annual_yield_difference_all_40_seeds.csv',index=False)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':220})
fig,axes=plt.subplots(3,2,figsize=(10.5,9),sharex=True,sharey=True,constrained_layout=True)
for ax,site in zip(axes.flat,sites):
 q=annual[annual.site.eq(site)]
 for seed,g in q.groupby('seed'):
  ax.plot(g.year,g.yield_difference_kg_ha,color='#7aaeb9',alpha=.42,lw=.9)
 med=q.groupby('year').yield_difference_kg_ha.median();mean=q.groupby('year').yield_difference_kg_ha.mean()
 ax.plot(med.index,med.values,color='#174c6b',lw=2,label='Seed median')
 ax.plot(mean.index,mean.values,color='#bf5746',lw=1.6,ls='--',label='Seed mean')
 ax.axhline(0,color='#333333',lw=.8)
 ax.set_title(site,fontweight='bold',loc='left');ax.grid(axis='y',alpha=.18)
 ax.set_xticks([2014,2017,2020,2023])
axes[2,1].set_visible(False)
for ax in axes[:,0]:ax.set_ylabel('PPO − reference yield (kg ha$^{-1}$)')
for ax in axes[2,:]:ax.set_xlabel('Evaluation year')
axes[0,0].legend(frameon=False,fontsize=8)
for ext in ['png','svg','pdf']:fig.savefig(OUT/f'figure_section31_annual_yield_difference.{ext}',bbox_inches='tight')
plt.close(fig)

# Descriptive table: frozen primary reference, full 8-seed distribution, and screen counts.
rows=[]
for site in sites:
 q=allp[allp.site.eq(site)];r=refs.loc[site]
 rows.append(dict(site=site,group='Frozen primary reference',n=1,yield_mean=r.grain_yield_kg_ha,yield_sd=np.nan,irrigation_mean=r.total_irrigation_mm,irrigation_sd=np.nan,n_mean=r.total_n_kg_ha,n_sd=np.nan,PFP_N_mean=r.PFP_N,PFP_N_valid_n=1,WP_ET_mean=np.nan,WP_ET_valid_n=0,gain_screen_n=np.nan,N3_screen_n=np.nan))
 rows.append(dict(site=site,group='Historical PPO 100K: all seeds',n=len(q),yield_mean=q.grain_yield_kg_ha.mean(),yield_sd=q.grain_yield_kg_ha.std(ddof=1),irrigation_mean=q.total_irrigation_mm.mean(),irrigation_sd=q.total_irrigation_mm.std(ddof=1),n_mean=q.total_n_kg_ha.mean(),n_sd=q.total_n_kg_ha.std(ddof=1),PFP_N_mean=q.PFP_N.mean(),PFP_N_valid_n=q.PFP_N.count(),WP_ET_mean=q.WP_ET_kg_m3.mean(),WP_ET_valid_n=q.WP_ET_kg_m3.count(),gain_screen_n=int(q.gain.fillna(False).sum()),N3_screen_n=int(q.N3.fillna(False).sum())))
table=pd.DataFrame(rows)
table.to_csv(OUT/'section31_numeric_summary_v1.csv',index=False)
print(table[['site','group','n','yield_mean','irrigation_mean','n_mean','PFP_N_mean','PFP_N_valid_n','WP_ET_mean','WP_ET_valid_n','gain_screen_n','N3_screen_n']].to_string(index=False))
