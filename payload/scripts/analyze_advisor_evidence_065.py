"""Read existing 2V02 outputs; no DSSAT, model loading, training or old-file writes."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/advisor_evidence_065_20261018_attempt02'
OUT.mkdir(exist_ok=False)
(OUT/'figures').mkdir()
SITES=['SY','LC','YC','HL','FQ']; REGIMES=['historical','augmented']; YEARS=list(range(2014,2024))
METRICS=['grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha','WP_ET_kg_m3','PFP_N']
sources={}
def read(p,**kw):
 p=Path(p);p=p if p.is_absolute() else ROOT/p
 sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
 return pd.read_csv(p,**kw)
def loadj(p):
 p=ROOT/p;sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
 return json.loads(p.read_text(encoding='utf-8-sig'))
def save(df,name):df.to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')
def md(df):
 def fmt(x):
  if pd.isna(x): return 'NA'
  if isinstance(x,(float,np.floating)):return f'{x:.2f}'
  return str(x).replace('|','/')
 return '| '+' | '.join(map(str,df.columns))+' |\n|'+'|'.join(['---']*len(df.columns))+'|\n'+'\n'.join('| '+' | '.join(fmt(x) for x in r)+' |' for r in df.itertuples(index=False,name=None))

annual=read('2V02/deliverables/all_80_policy_800_year_metrics.csv')
assert len(annual)==800 and not annual.duplicated(['site','regime','seed','year']).any()
assert annual.groupby(['site','regime','seed']).year.apply(lambda x:set(x)==set(YEARS)).all()
assert not annual[METRICS[:4]].isna().any().any()
means=annual.groupby(['site','regime','seed'])[METRICS].mean().reset_index()
frozen_means=read('2V02/deliverables/seed_means.csv')
check=means.merge(frozen_means,on=['site','regime','seed'],suffixes=('_r','_f'),validate='one_to_one')
for m in METRICS:assert np.allclose(check[m+'_r'],check[m+'_f'],equal_nan=True,atol=1e-7)
assert annual.loc[annual.total_n_kg_ha.eq(0),'PFP_N'].isna().all()

# All 80 baseline panels are read, reconciled, and then deduplicated by site-year-scenario.
bases=[]
for site in SITES:
 for regime in REGIMES:
  for seed in range(8):
   p=f'2V02/deliverables/{site}/{regime}/seed_{seed:02d}/tables/yearly_metrics.csv'
   d=read(p);d.scenario=d.scenario.fillna('null')
   q=d[~d.scenario.str.startswith('ppo')].copy();q['site']=site;bases.append(q)
bases=pd.concat(bases,ignore_index=True)
spread=bases.groupby(['site','year','scenario'])[METRICS[:3]].agg(lambda x:x.max()-x.min())
assert spread.max().max()<1e-8
bases=bases.drop_duplicates(['site','year','scenario'])
save(bases,'baseline_150_site_years')
expert=bases[bases.scenario.eq('official_extension_expert')]
expert_means=expert.groupby('site')[METRICS].mean()
base_means=bases.groupby(['site','scenario'])[METRICS].mean().reset_index()
save(base_means,'baseline_15_site_scenarios')
annual=annual.merge(expert[['site','year']+METRICS[:3]].rename(columns={m:'expert_'+m for m in METRICS[:3]}),on=['site','year'],validate='many_to_one')
annual['yield_delta_expert']=annual.grain_yield_kg_ha-annual.expert_grain_yield_kg_ha
annual['yield_pct_expert']=100*annual.yield_delta_expert/annual.expert_grain_yield_kg_ha
save(annual,'annual_800_with_expert')

# Reconstruct all event streams, including replacing only FQ 2018 with corrected outputs.
old=read('results/ppt_results_update_064/all_80_frozen_reference_screen.csv')
event_stats=[];event_years=[];event_closure=[];expert_event_candidates=[]
for r in old.itertuples(index=False):
 site,regime,seed=r.site,r.regime,int(r.seed)
 if site in ['SY','LC'] and regime=='augmented':
  stem='046_06_sya' if site=='SY' else '053_03_lca'
  p=f'results/sylc_external_weather_060/five_scenario_archive/{site}/seed_{seed:02d}/tables/{stem}_five_scenario_management_events.csv'
 elif site=='YC' and regime=='historical':p=r.source
 else:p=r.source
 raw=read(p)
 if 'scenario' in raw:
  er=raw[raw.scenario.eq('official_extension_expert')]
  if len(er):
   ic='irrigation_executed_mm'
   if ic in er:
    expert_event_candidates.append(dict(site=site,regime=regime,seed=seed,count=len(er[er[ic]>0])/10,source=p))
 if site=='YC' and regime=='historical':
  d=raw.rename(columns={'evaluation_weather_year':'year','irrigation_action_mm':'irrigation_executed_mm','fertilizer_action_kgN_ha':'nitrogen_executed_kg_ha'})
 elif site=='YC':d=raw.rename(columns={'irrigation':'irrigation_executed_mm','nitrogen':'nitrogen_executed_kg_ha'})
 else:
  scen='rl_candidate' if site in ['SY','LC'] else f'ppo_seed_{seed}'
  d=raw[raw.scenario.eq(scen)].copy()
 if site=='FQ':
  if regime=='augmented':p2=f'results/fqa_wgen_052_corrected2018_231/seed_{seed:02d}/corrected2018_daily.csv'
  elif seed<7:p2=f'results/hl_fq_8seed_cross_site/055_03_native_auto_corrected2018/replays/FQ/seed{seed}/corrected2018_ppo_daily.csv'
  else:p2='results/version2_fq_seed7_corrected2018_063/seed7/corrected2018_ppo_daily.csv'
  corrected=read(p2);assert set(corrected.year)=={2018}
  d=pd.concat([d[d.year.ne(2018)],corrected],ignore_index=True)
 ic,nc='irrigation_executed_mm','nitrogen_executed_kg_ha'
 d=d[d.year.isin(YEARS)&((d[ic]>0)|(d[nc]>0))].copy()
 signatures=[];n_irrig=0;n_small=0;n_n=0;min_gaps=[]
 for year in YEARS:
  q=d[d.year.eq(year)].sort_values(['dap',ic,nc]);i=q[q[ic]>0];n=q[q[nc]>0]
  signatures.append(tuple(zip(q.dap.round(3),q[ic].round(3),q[nc].round(3))))
  n_irrig+=len(i);n_small+=int(i[ic].le(15).sum());n_n+=len(n)
  if len(i)>1:min_gaps.extend(np.diff(i.dap).tolist())
  a=annual[(annual.site==site)&(annual.regime==regime)&(annual.seed==seed)&(annual.year==year)].iloc[0]
  erri=i[ic].sum()-a.total_irrigation_mm;errn=n[nc].sum()-a.total_n_kg_ha
  event_closure.append(dict(site=site,regime=regime,seed=seed,year=year,irrigation_error=erri,nitrogen_error=errn))
  event_years.append(dict(site=site,regime=regime,seed=seed,year=year,irrigation_events=len(i),nitrogen_events=len(n),small_events=int(i[ic].le(15).sum()),total_irrigation_mm=i[ic].sum(),total_n_kg_ha=n[nc].sum()))
 event_stats.append(dict(site=site,regime=regime,seed=seed,irrigation_events_per_year=n_irrig/10,nitrogen_events_per_year=n_n/10,small_15mm_fraction=n_small/n_irrig if n_irrig else np.nan,irrigation_events_total=n_irrig,distinct_action_schedules=len(set(signatures)),minimum_irrigation_gap=min(min_gaps) if min_gaps else np.nan,event_source=str(p)))
closure=pd.DataFrame(event_closure);save(closure,'event_metric_closure_800')
assert closure[['irrigation_error','nitrogen_error']].abs().max().max()<.11,closure.loc[closure.irrigation_error.abs()>.11].to_string()
ops=pd.DataFrame(event_stats);save(ops,'operations_80_2V02');save(pd.DataFrame(event_years),'operations_800_2V02')
save(pd.DataFrame(expert_event_candidates),'expert_event_source_checks')
expert_counts=pd.DataFrame(expert_event_candidates).groupby('site')['count'].agg(['min','max'])
assert (expert_counts['max']-expert_counts['min']).max()<1e-8
# YC streams contained only PPO actions; supply its archived expert explicitly.
# FQ replaces the old frequency with the corrected expert event archive.
for site,p in [('YC','benchmark_results/055_03_yca_lowIC_055_00_yca_lowIC_expanded_action_maskableppo_auto_nstd050_minimal_five_scenario_figures_ckpt100000/tables/055_03_yca_five_scenario_management_events.csv'),('FQ','results/hl_fq_8seed_cross_site/055_03_native_auto_corrected2018/FQ/seed4/tables/fq_seed4_five_scenario_management_events.csv')]:
 ed=read(p);ed=ed[ed.scenario.eq('official_extension_expert')]
 assert set(ed.year)==set(YEARS)
 count=int(ed.irrigation_executed_mm.gt(0).sum())/10
 expert_counts.loc[site,['min','max']]=count
save(expert_counts.reset_index(),'expert_event_counts_current')
joint=means.merge(ops,on=['site','regime','seed'],validate='one_to_one')
for m in METRICS[:3]:joint['expert_'+m]=joint.site.map(expert_means[m]);joint['delta_'+m]=joint[m]-joint['expert_'+m]
joint['yield_pct_expert']=100*joint.delta_grain_yield_kg_ha/joint.expert_grain_yield_kg_ha
joint['expert_irrigation_events_per_year']=joint.site.map(expert_counts['min'])
assert joint.expert_irrigation_events_per_year.notna().all()
joint['frequency_ratio_expert']=joint.irrigation_events_per_year/joint.expert_irrigation_events_per_year
joint['above_expert_yield']=joint.delta_grain_yield_kg_ha>0
joint['no_greater_inputs']=(joint.delta_total_irrigation_mm<=1e-6)&(joint.delta_total_n_kg_ha<=1e-6)
joint['small_share_above_two_thirds']=joint.small_15mm_fraction>2/3
joint['fixed_full_sequence']=joint.distinct_action_schedules.eq(1)
joint['frequency_above_1p5_expert']=joint.frequency_ratio_expert>1.5
joint['behavior_flag']=joint.small_share_above_two_thirds|joint.fixed_full_sequence|joint.frequency_above_1p5_expert
joint['annual_years_below_95pct_expert']=joint.apply(lambda r:int((annual[(annual.site==r.site)&(annual.regime==r.regime)&(annual.seed==r.seed)].yield_pct_expert < -5).sum()),axis=1)
joint['baseline_dominators']=''
for ix,r in joint.iterrows():
 dom=[]
 for b in base_means[base_means.site.eq(r.site)].itertuples():
  # Exact three-objective comparison; equality tolerance only for floating point.
  if b.grain_yield_kg_ha>=r.grain_yield_kg_ha-1e-7 and b.total_irrigation_mm<=r.total_irrigation_mm+1e-7 and b.total_n_kg_ha<=r.total_n_kg_ha+1e-7:
   if b.grain_yield_kg_ha>r.grain_yield_kg_ha+1e-7 or b.total_irrigation_mm<r.total_irrigation_mm-1e-7 or b.total_n_kg_ha<r.total_n_kg_ha-1e-7:dom.append(b.scenario)
 joint.at[ix,'baseline_dominators']=';'.join(dom)
save(joint,'joint_80_2V02')
top=joint.sort_values(['grain_yield_kg_ha','seed'],ascending=[False,True]).groupby(['site','regime'],sort=False).head(1)
top=top.set_index(['site','regime']).reindex(pd.MultiIndex.from_product([SITES,REGIMES],names=['site','regime'])).reset_index()
save(top,'top_yield_seed_per_cohort_descriptive')
counts=joint.groupby(['site','regime']).agg(n=('seed','size'),above_expert=('above_expert_yield','sum'),small_share_gt_2_3=('small_share_above_two_thirds','sum'),fixed_sequences=('fixed_full_sequence','sum'),frequency_gt_1p5=('frequency_above_1p5_expert','sum'),behavior_flags=('behavior_flag','sum'))
save(counts.reset_index(),'cohort_counts')
high=joint[joint.above_expert_yield];save(high,'above_expert_policies')

rng=np.random.default_rng(20261018);effect=[];summ=[]
for site in SITES:
 h=joint[(joint.site==site)&(joint.regime=='historical')];a=joint[(joint.site==site)&(joint.regime=='augmented')]
 for regime,q in [('historical',h),('augmented',a)]:
  rec=dict(site=site,regime=regime)
  for m in METRICS:
   rec.update({m+'_mean':q[m].mean(),m+'_sd':q[m].std(ddof=1),m+'_median':q[m].median(),m+'_q25':q[m].quantile(.25),m+'_q75':q[m].quantile(.75),m+'_min':q[m].min(),m+'_max':q[m].max(),m+'_n_defined':q[m].notna().sum()})
  summ.append(rec)
 for m in METRICS:
  x=h[m].dropna().to_numpy();y=a[m].dropna().to_numpy()
  # Independent seed resampling; fixed validation years, no resampling of year rows.
  bx=x[rng.integers(len(x),size=(20000,len(x)))].mean(1);by=y[rng.integers(len(y),size=(20000,len(y)))].mean(1)
  lo,hi=np.quantile(by-bx,[.025,.975]);effect.append(dict(site=site,metric=m,historical_mean=x.mean(),augmented_mean=y.mean(),delta=y.mean()-x.mean(),delta_percent=100*(y.mean()-x.mean())/x.mean(),ci_low=lo,ci_high=hi,historical_n=len(x),augmented_n=len(y),method='independent seed percentile bootstrap 20000; years fixed; conditional on recorded contracts'))
effects=pd.DataFrame(effect);save(effects,'weather_route_effects_seed_bootstrap');save(pd.DataFrame(summ),'cohort_descriptive_statistics')
# Leave-one-year sensitivity, including explicit exclusion of FQ2018; descriptive only.
loo=[]
for site in SITES:
 for omitted in YEARS:
  q=annual[(annual.site==site)&annual.year.ne(omitted)]
  delta=q[q.regime.eq('augmented')].grain_yield_kg_ha.mean()-q[q.regime.eq('historical')].grain_yield_kg_ha.mean()
  loo.append(dict(site=site,omitted_year=omitted,yield_difference_kg_ha=delta))
save(pd.DataFrame(loo),'leave_one_year_weather_effects')
# Continuous exploratory thresholds, without historical site exception or candidate anchor.
scan=[]
for cutoff in np.linspace(0,1,21):
 for ratio in np.arange(1,2.01,.1):
  selected=joint.above_expert_yield&joint.no_greater_inputs&(joint.small_15mm_fraction.fillna(0)<=cutoff)&(joint.frequency_ratio_expert<=ratio+1e-8)&(joint.distinct_action_schedules>=2)
  scan.append(dict(max_small_fraction=cutoff,max_frequency_ratio=ratio,count=int(selected.sum())))
save(pd.DataFrame(scan),'exploratory_threshold_scan_no_exceptions')

# Static configuration evidence: do not import any training runtime or deserialize models.
registry=read('2V02/MODEL_REGISTRY.csv');contract=[];config_records=[]
canonical=loadj('results/yc_random_weather_ppo/004_05/config/canonical_yc_ppo_config.json')
for r in registry.itertuples():
 model=Path(r.model_path);parts=model.parts
 if r.site=='YC':p=model.parent.parent/'training_config.json'
 elif r.regime=='augmented' and r.site in ['HL','FQ']:p=model.parent.parent/'effective_config.json'
 else:
  runroot=Path(*parts[:2]);candidates=list((ROOT/runroot/'configs').glob('config_032_00*.yaml'));p=candidates[0].relative_to(ROOT) if candidates else None
 if p and (ROOT/p).exists():
  if str(p).endswith('json'):cfg=loadj(str(p))
  else:
   import yaml
   q=ROOT/p;sources[str(p)]=hashlib.sha256(q.read_bytes()).hexdigest();cfg=yaml.safe_load(q.read_text(encoding='utf-8'))
  ppo=cfg.get('effective_ppo',cfg.get('ppo',{}));grid=cfg.get('action_grid',cfg.get('discrete_actions',{}));safety=cfg.get('action_safety',{});reward=cfg.get('reward',{})
  common_ppo=ppo==canonical['ppo_hyperparameters']
  levels=grid.get('irrigation_levels')==[0.,15.,30.,45.] and grid.get('nitrogen_levels')==[0.,40.,80.,120.]
  config_records.append(dict(site=r.site,regime=r.regime,seed=r.seed,config_source=str(p),ppo_match_canonical=common_ppo,grid_match=levels,base_declared_steps=cfg.get('total_timesteps',cfg.get('total_timesteps_requested')),irrigation_cap_in_file=safety.get('season_irrigation_soft_limit'),guardrail_in_file='swfac_guardrail_process_penalty' in reward,file_role='effective' if str(p).endswith('json') else 'base template; runtime wrapper overrides; not authoritative effective safety'))
save(pd.DataFrame(config_records),'config_file_audit_80')
# Detailed YC matched effective configuration check across all seeds.
yc_match=[]
for seed in range(8):
 rr=registry[(registry.site=='YC')&(registry.seed==seed)]
 cs={r.regime:loadj(str(Path(r.model_path).parent.parent/'training_config.json')) for r in rr.itertuples()}
 for key in ['effective_ppo','action_grid','action_safety','normalization','reward','checkpoint_steps','total_timesteps_requested']:
  yc_match.append(dict(seed=seed,component=key,equal=cs['historical'][key]==cs['augmented'][key]))
save(pd.DataFrame(yc_match),'yc_effective_contract_comparison_56')
for site in SITES:
 contract.append(dict(site=site,checkpoint='80/80 model registry entries 100K',baseline_outputs='16 panels per site identical for each of 10 years',hyperparameters='base/effective files inspected; see config audit',action_grid='0/15/30/45 mm x 0/40/80/120 kgN/ha in config files',reward_safety=('all 8 historical/augmented effective pairs equal for 7 recorded components' if site=='YC' else 'base templates partly encode overrides; full effective runtime closure NOT certified'),initialization=('originIC' if site in ['SY','FQ'] else 'lowIC'),weather_route={'SY':'external weather augmentation 059','LC':'external weather augmentation 059','YC':'WGEN 004_03/004_05; actual training daily weather incomplete','HL':'WGEN GPCC_RAW 053; native FIELD caveat','FQ':'multiyear WGEN 051/052; corrected2018 evaluation'}[site],causal_status='conditional route comparison; no unrestricted causal claim'))
save(pd.DataFrame(contract),'contract_matrix_first_pass')

# Figure contract: quantitative grids; all seeds retained, fixed years, no significance stars.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})
COLORS={'historical':'#4477AA','augmented':'#EE9944'}
PDF=PdfPages(OUT/'数字与图表_五站PPO第一轮分析.pdf')
def finish(fig,name,caption):
 fig.savefig(OUT/'figures'/f'{name}.png',dpi=180,bbox_inches='tight');fig.savefig(OUT/'figures'/f'{name}.svg',bbox_inches='tight');PDF.savefig(fig,bbox_inches='tight');plt.close(fig)
 (OUT/'figures'/f'{name}_caption.txt').write_text(caption,encoding='utf-8')

fig,axs=plt.subplots(1,5,figsize=(15,4.8),sharey=True)
for ax,site in zip(axs,SITES):
 for j,regime in enumerate(REGIMES):
  q=joint[(joint.site==site)&(joint.regime==regime)].sort_values('seed');x=j+np.linspace(-.12,.12,8)
  ax.scatter(x,q.yield_pct_expert,c=COLORS[regime],s=32,zorder=3)
  ax.errorbar(j,q.yield_pct_expert.mean(),yerr=q.yield_pct_expert.std(ddof=1),fmt='_',color='black',capsize=5,ms=17,zorder=4)
 ax.axhline(0,c='gray',ls='--',lw=.8);ax.set_title(site);ax.set_xticks([0,1],['Historical','Augmented'],rotation=20);ax.grid(axis='y',alpha=.2)
axs[0].set_ylabel('Ten-year mean yield relative to expert (%)')
fig.suptitle('1  A high-yield seed does not establish cohort reliability',fontsize=15,y=1.04)
fig.text(.5,-.02,'Each dot = one seed (n=8 per cohort). Black marks = mean ± seed SD. Expert = 0%. Version 2V02.',ha='center')
fig.tight_layout();finish(fig,'fig1_all_seed_yield_vs_expert','所有80seed；专家为本站统一基线。误差线为seed间样本SD，不是置信区间。')

fig,axs=plt.subplots(1,4,figsize=(15,5),sharey=True)
for ax,m,title in zip(axs,METRICS[:4],['Yield (kg/ha)','Irrigation (mm)','Nitrogen (kgN/ha)','WP_ET (kg/m³)']):
 q=effects[effects.metric.eq(m)].set_index('site').loc[SITES];y=np.arange(5)
 ax.errorbar(q.delta,y,xerr=[q.delta-q.ci_low,q.ci_high-q.delta],fmt='o',c='#4477AA',capsize=4)
 ax.axvline(0,c='gray',ls='--',lw=.8);ax.set_title(title);ax.set_yticks(y,SITES);ax.invert_yaxis() if not ax.yaxis_inverted() else None;ax.grid(axis='x',alpha=.2)
 for yy,r in enumerate(q.itertuples()):ax.annotate(f'{r.delta:+.2f}',(r.delta,yy),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
fig.suptitle('2  Augmentation effects vary across sites and resources',fontsize=15,y=1.02)
fig.text(.5,-.02,'Augmented − historical. 95% independent-seed bootstrap intervals; fixed 2014–2023 years; conditional on recorded contracts.',ha='center',fontsize=9)
fig.tight_layout();finish(fig,'fig2_route_differences_intervals','20000次独立seed百分位bootstrap；固定10验证年，不作年度独立抽样，不代表站点总体或未来天气区间。')

fig,axs=plt.subplots(2,5,figsize=(15,7.8),sharey='row')
for k,site in enumerate(SITES):
 for regime in REGIMES:
  q=joint[(joint.site==site)&(joint.regime==regime)]
  for row,col in [(0,'small_15mm_fraction'),(1,'distinct_action_schedules')]:
   axs[row,k].scatter(q[col]*100 if row==0 else q[col],q.yield_pct_expert,c=COLORS[regime],s=35,alpha=.8,label=regime)
   t=top[(top.site==site)&(top.regime==regime)].iloc[0]
   axs[row,k].scatter(t[col]*100 if row==0 else t[col],t.yield_pct_expert,c=COLORS[regime],marker='*',s=200,edgecolor='black',lw=.5,zorder=4)
   axs[row,k].axhline(0,c='gray',ls='--',lw=.6);axs[row,k].grid(alpha=.15)
 axs[0,k].axvline(200/3,c='gray',ls=':',lw=.9);axs[0,k].set_xlim(-4,104);axs[0,k].set_title(site);axs[0,k].set_xlabel('Small irrigation events (%)')
 axs[1,k].axvline(1,c='gray',ls=':',lw=.9);axs[1,k].set_xlabel('Distinct full annual schedules');axs[1,k].set_xticks([1,5,10])
axs[0,0].set_ylabel('Yield relative to expert (%)');axs[1,0].set_ylabel('Yield relative to expert (%)')
axs[0,4].legend(loc='lower right',fontsize=8)
fig.suptitle('3  Yield and management behavior describe different policy properties',fontsize=15,y=1.02)
fig.text(.5,-.015,'Stars = highest-yield seed in each cohort (descriptive, selected after evaluation). Dotted lines are exploratory references, not field feasibility limits.',ha='center',fontsize=9)
fig.tight_layout();finish(fig,'fig3_yield_behavior_joint','2V02重建事件，全部80策略；高产与行为逐策略对应。零灌溉策略小灌比例未定义，未画在上排，其余面板保留。')

fig,ax=plt.subplots(figsize=(15,6.3));ax.axis('off')
tt=top[['site','regime','seed','yield_pct_expert','total_irrigation_mm','total_n_kg_ha','irrigation_events_per_year','small_15mm_fraction','distinct_action_schedules']].copy()
rows=[]
for r in tt.itertuples(index=False):rows.append([r.site,'Hist.' if r.regime=='historical' else 'Aug.',r.seed,f'{r.yield_pct_expert:+.2f}',f'{r.total_irrigation_mm:.1f}',f'{r.total_n_kg_ha:.1f}',f'{r.irrigation_events_per_year:.1f}',f'{r.small_15mm_fraction*100:.1f}' if pd.notna(r.small_15mm_fraction) else 'NA',r.distinct_action_schedules])
table=ax.table(cellText=rows,colLabels=['Site','Route','Seed','Yield Δ (%)','I (mm)','N (kg/ha)','I events/year','Small I (%)','Schedules'],loc='center',cellLoc='center')
table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,2)
for (r,c),cell in table.get_celld().items():
 cell.set_edgecolor('#dddddd')
 if r==0:cell.set_facecolor('#e5edf5');cell.set_text_props(weight='bold')
 elif r%2==0:cell.set_facecolor('#f5f5f5')
ax.set_title('4  What yield-only selection would present as the best policy',fontsize=15,pad=20)
fig.text(.5,.035,'Highest numerical ten-year mean per cohort; not independently selected or validated. Near-ties are not evidence of meaningful yield superiority.',ha='center',fontsize=9)
finish(fig,'fig4_yield_only_top_candidates','每组按十年均产最大值取1个，不按行为再挑选；含近似并列。不是推荐部署名单。')

grid=pd.DataFrame(scan).pivot(index='max_frequency_ratio',columns='max_small_fraction',values='count')
fig,ax=plt.subplots(figsize=(10,5));im=ax.imshow(grid.values,origin='lower',aspect='auto',cmap='Blues',vmin=0,vmax=max(1,grid.values.max()))
ax.set_xticks(range(0,21,2),[f'{x:.1f}' for x in grid.columns[::2]]);ax.set_yticks(range(0,11,2),[f'{x:.1f}' for x in grid.index[::2]])
ax.set_xlabel('Maximum small-irrigation fraction');ax.set_ylabel('Maximum irrigation frequency / expert')
for y in range(len(grid)):
 for x in range(0,len(grid.columns),2):ax.text(x,y,str(int(grid.iloc[y,x])),ha='center',va='center',fontsize=8,color='white' if grid.iloc[y,x]>grid.values.max()*.6 else 'black')
fig.colorbar(im,ax=ax,label='Number of policies (of 80)')
ax.set_title('5  Candidate counts depend on explicit decision assumptions',pad=15)
fig.text(.5,-.02,'Illustrative screen only: yield > expert; I and N ≤ expert; ≥2 distinct schedules. No site exception or prior-candidate anchor. Not the old 233 screen.',ha='center',fontsize=8)
fig.tight_layout();finish(fig,'fig5_threshold_sensitivity','新的说明性阈值扫描，非原233筛选，不称成功率；固定产量高于专家、两投入不高于专家、序列≥2，不作最优阈值选择。')
PDF.close()

quality={'annual_rows':len(annual),'policies':len(joint),'baseline_unique_rows':len(bases),'baseline_spread_max':float(spread.max().max()),'recomputed_means_match':True,'event_rows':len(closure),'max_event_irrigation_error_mm':float(closure.irrigation_error.abs().max()),'max_event_N_error_kg_ha':float(closure.nitrogen_error.abs().max()),'zero_N_PFP_undefined':True,'all_models_checkpoint_100K':bool(registry.checkpoint.eq(100000).all()),'n_config_files_read':len(config_records),'YC_56_effective_component_matches':bool(pd.DataFrame(yc_match).equal.all()),'no_training_or_simulation':True,'python':sys.executable,'bootstrap_seed':20261018,'bootstrap_replicates':20000,'notes':['Bundled Python lacks matplotlib; pre-existing host Python 3.9.2 matplotlib used; no package installation.','Null scenario string parsed as NA by pandas; explicitly restored to null before baseline comparisons.','Effective runtime closure for non-YC reward/safety and initialization not fully certified; base YAML values are not runtime values.']}
(OUT/'quality_checks.json').write_text(json.dumps(quality,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'source_sha256.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'figure_contract.md').write_text('Scientific argument: evaluate all policies against same-site references, then show whether yield-only candidate presentation omits management properties. Five quantitative grids. Python/matplotlib existing project workflow. PNG 180 dpi for presentation; editable SVG; multipage PDF. Each panel uses observed archived results; no generated data, no significance stars. Means/SD and bootstrap uncertainty are distinguished. Sources/units/version retained in CSV and captions. Source files read only.\n',encoding='utf-8')
summary={'above_expert':len(high),'above_expert_with_behavior_flag':int(high.behavior_flag.sum()),'all_small_share_gt_2_3':int(joint.small_share_above_two_thirds.sum()),'all_fixed_sequences':int(joint.fixed_full_sequence.sum()),'frequency_gt_1p5':int(joint.frequency_above_1p5_expert.sum()),'top10_behavior_flags':int(top.behavior_flag.sum()),'top10_small':int(top.small_share_above_two_thirds.sum()),'top10_fixed':int(top.fixed_full_sequence.sum()),'top10_frequency':int(top.frequency_above_1p5_expert.sum()),'baseline_dominated':int(joint.baseline_dominators.ne('').sum())}
(OUT/'key_numbers.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(quality,ensure_ascii=False));print(json.dumps(summary,ensure_ascii=False));print(top[['site','regime','seed','grain_yield_kg_ha','yield_pct_expert','small_15mm_fraction','distinct_action_schedules']].to_string(index=False));print(effects[effects.metric.eq('grain_yield_kg_ha')][['site','delta','ci_low','ci_high']].to_string(index=False))
