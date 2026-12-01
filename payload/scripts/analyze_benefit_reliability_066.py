"""Second-stage post-hoc evidence analysis. Read only existing research artifacts."""
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import hashlib,json,sys,warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT=Path(__file__).resolve().parents[1]
PREV=ROOT/'results/advisor_evidence_065_20261018_attempt02'
OUT=ROOT/'results/benefit_reliability_066_20261019'
RULE=ROOT/'configs/066_benefit_reliability_posthoc_rules_20261019.json'
STAMP=json.loads((OUT/'RULES_FIXED_BEFORE_COMPUTE.json').read_text(encoding='utf-8-sig'))
RULE_HASH=hashlib.sha256(RULE.read_bytes()).hexdigest()
assert RULE_HASH==STAMP['sha256'].lower()
if (OUT/'COMPUTATION_STARTED.json').exists():raise FileExistsError('Computation already started; refuse overwrite')
(OUT/'COMPUTATION_STARTED.json').write_text(json.dumps({'at_utc':datetime.now(timezone.utc).isoformat(),'rules_sha256':RULE_HASH},indent=2),encoding='utf-8')
(OUT/'figures').mkdir(exist_ok=False)
SITES=['SY','LC','YC','HL','FQ'];REGIMES=['historical','augmented'];YEARS=list(range(2014,2024));KEY=['site','regime','seed'];EPS=1e-8
inputs={str(RULE.relative_to(ROOT)):RULE_HASH}
def read(p,**kwargs):
 p=Path(p);p=p if p.is_absolute() else ROOT/p
 inputs[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
 return pd.read_csv(p,**kwargs)
def save(d,name):d.to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')
def md(d):
 def f(x):
  if pd.isna(x):return 'NA'
  if isinstance(x,(float,np.floating)):return f'{x:.2f}'
  return str(x).replace('|','/')
 return '| '+' | '.join(d.columns)+' |\n|'+'|'.join(['---']*len(d.columns))+'|\n'+'\n'.join('| '+' | '.join(f(x) for x in row)+' |' for row in d.itertuples(index=False,name=None))

d=read(PREV/'joint_80_2V02.csv');a=read(PREV/'annual_800_with_expert.csv');b=read(PREV/'baseline_150_site_years.csv');b.scenario=b.scenario.fillna('null')
assert len(d)==80 and len(a)==800 and not d.duplicated(KEY).any() and not a.duplicated(KEY+['year']).any()
bm=b.groupby(['site','scenario'])[['grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha']].mean()
refs=['official_extension_expert','recorded_farmer_template']
primary={site:max(refs,key=lambda x:(bm.loc[(site,x),'grain_yield_kg_ha'],x==refs[0])) for site in SITES}
rt=[]
for site in SITES:
 for ref in refs:
  row=bm.loc[(site,ref)];rt.append(dict(site=site,reference=ref,is_primary=ref==primary[site],**row.to_dict()))
save(pd.DataFrame(rt),'reference_real_scenarios')

# Test-action diversity is separate from training replication and model identity.
model_registry=read('2V02/MODEL_REGISTRY.csv');model_checks=[]
for r in model_registry.itertuples():
 p=ROOT/r.model_path
 if not p.exists():p=ROOT/'2V02'/r.model_path
 sha=hashlib.sha256(p.read_bytes()).hexdigest()
 model_checks.append(dict(site=r.site,regime=r.regime,seed=r.seed,sha256=sha,manifest_matches=sha==r.model_sha256.lower(),path=str(p.relative_to(ROOT))))
mc=pd.DataFrame(model_checks);save(mc,'model_identity_80');assert mc.manifest_matches.all()
behavior=[];signatures={};annual_behavior=[];closure=[]
for r in d.itertuples():
 raw=read(r.event_source)
 if r.site=='YC' and r.regime=='historical':
  e=raw.rename(columns={'evaluation_weather_year':'year','irrigation_action_mm':'irrigation_executed_mm','fertilizer_action_kgN_ha':'nitrogen_executed_kg_ha'})
 elif r.site=='YC':e=raw.rename(columns={'irrigation':'irrigation_executed_mm','nitrogen':'nitrogen_executed_kg_ha'})
 else:
  scen='rl_candidate' if r.site in ['SY','LC'] else f'ppo_seed_{r.seed}'
  e=raw[raw.scenario.eq(scen)].copy()
 if r.site=='FQ':
  if r.regime=='augmented':p=f'results/fqa_wgen_052_corrected2018_231/seed_{r.seed:02d}/corrected2018_daily.csv'
  elif r.seed<7:p=f'results/hl_fq_8seed_cross_site/055_03_native_auto_corrected2018/replays/FQ/seed{r.seed}/corrected2018_ppo_daily.csv'
  else:p='results/version2_fq_seed7_corrected2018_063/seed7/corrected2018_ppo_daily.csv'
  e=pd.concat([e[e.year.ne(2018)],read(p)],ignore_index=True)
 ic,nc='irrigation_executed_mm','nitrogen_executed_kg_ha';e=e[e.year.isin(YEARS)&((e[ic]>0)|(e[nc]>0))].copy()
 sigs=[];doses=[]
 for year in YEARS:
  q=e[e.year.eq(year)].sort_values(['dap',ic,nc]);sig=tuple(zip(q.dap.round(3),q[ic].round(3),q[nc].round(3)));dose=tuple(zip(q[ic].round(3),q[nc].round(3)))
  sigs.append(sig);doses.append(dose)
  target=a[(a.site==r.site)&(a.regime==r.regime)&(a.seed==r.seed)&(a.year==year)].iloc[0]
  closure.append(dict(site=r.site,regime=r.regime,seed=r.seed,year=year,I_error=q[ic].sum()-target.total_irrigation_mm,N_error=q[nc].sum()-target.total_n_kg_ha))
  annual_behavior.append(dict(site=r.site,regime=r.regime,seed=r.seed,year=year,signature=json.dumps(sig),dose_only_signature=json.dumps(dose)))
 full=tuple(zip(YEARS,sigs));h=hashlib.sha256(json.dumps(full,separators=(',',':')).encode()).hexdigest()
 signatures[(r.site,r.regime,r.seed)]=full
 ct=Counter(sigs);dc=Counter(doses)
 behavior.append(dict(site=r.site,regime=r.regime,seed=r.seed,ten_year_action_sha256=h,distinct_annual_sequences=len(ct),modal_sequence_year_fraction=max(ct.values())/10,dose_only_modal_year_fraction=max(dc.values())/10,distinct_dose_only_sequences=len(dc)))
cl=pd.DataFrame(closure);save(cl,'event_closure_recheck_800');assert cl[['I_error','N_error']].abs().max().max()<EPS
behavior=pd.DataFrame(behavior);save(pd.DataFrame(annual_behavior),'annual_action_signatures_800')
dups=[]
for site in SITES:
 q=behavior[behavior.site.eq(site)]
 for h,group in q.groupby('ten_year_action_sha256'):
  if len(group)>1:dups.append(dict(site=site,behavior_sha256=h,n_policies=len(group),policies=';'.join(f'{r.regime}:seed{r.seed}' for r in group.itertuples())))
save(pd.DataFrame(dups,columns=['site','behavior_sha256','n_policies','policies']),'duplicate_tested_behavior_groups')
diversity=[]
for site in SITES:
 for regime in REGIMES+['both']:
  q=behavior[behavior.site.eq(site)&(True if regime=='both' else behavior.regime.eq(regime))]
  diversity.append(dict(site=site,regime=regime,n_models=len(q),unique_tested_ten_year_behaviors=q.ten_year_action_sha256.nunique(),distinct_model_file_hashes=mc[(mc.site==site)&(True if regime=='both' else mc.regime.eq(regime))].sha256.nunique(),median_modal_year_fraction=q.modal_sequence_year_fraction.median(),n_modal_at_least_90pct=int(q.modal_sequence_year_fraction.ge(.9).sum()),n_exactly_fixed=int(q.modal_sequence_year_fraction.eq(1).sum())))
save(pd.DataFrame(diversity),'behavior_diversity_and_model_counts')
d=d.merge(behavior,on=KEY,validate='one_to_one')
assert d.distinct_action_schedules.eq(d.distinct_annual_sequences).all()

def conditions(q,gain=1,loss=5,saving=10):
 y=q.yield_delta_pct.to_numpy();ip=q.I_delta_pct.to_numpy();npct=q.N_delta_pct.to_numpy()
 gainmask=y>EPS if gain==0 else y>=gain-EPS
 floor=y>=-loss-EPS
 noinputs=(ip<=EPS)&(npct<=EPS)
 strictsaving=(ip<-EPS)|(npct<-EPS)
 savingmask=((ip<=-saving+EPS)|(npct<=-saving+EPS))&strictsaving
 conserve=floor&noinputs&savingmask
 return gainmask,floor,noinputs,conserve
records=[];annual_ref_rows=[]
for reference_kind in ['primary','expert','recorded']:
 for r in d.itertuples():
  ref=primary[r.site] if reference_kind=='primary' else refs[0] if reference_kind=='expert' else refs[1]
  bmean=bm.loc[(r.site,ref)];row=r._asdict();row.update(reference_kind=reference_kind,reference_scenario=ref)
  row['reference_yield']=bmean.grain_yield_kg_ha;row['reference_I']=bmean.total_irrigation_mm;row['reference_N']=bmean.total_n_kg_ha
  row['yield_delta_kg_ha']=r.grain_yield_kg_ha-row['reference_yield'];row['yield_delta_pct']=100*row['yield_delta_kg_ha']/row['reference_yield']
  row['I_delta_mm']=r.total_irrigation_mm-row['reference_I'];row['N_delta_kg_ha']=r.total_n_kg_ha-row['reference_N']
  row['I_delta_pct']=100*row['I_delta_mm']/row['reference_I'] if row['reference_I']>0 else (0 if r.total_irrigation_mm==0 else np.inf)
  row['N_delta_pct']=100*row['N_delta_kg_ha']/row['reference_N'] if row['reference_N']>0 else (0 if r.total_n_kg_ha==0 else np.inf)
  aq=a[(a.site==r.site)&(a.regime==r.regime)&(a.seed==r.seed)].merge(b[(b.site==r.site)&b.scenario.eq(ref)][['year','grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha']],on='year',suffixes=('','_ref'),validate='one_to_one')
  aq['yield_delta_pct']=100*(aq.grain_yield_kg_ha-aq.grain_yield_kg_ha_ref)/aq.grain_yield_kg_ha_ref
  worst=aq.loc[aq.yield_delta_pct.idxmin()]
  row['annual_yield_wins']=int(aq.yield_delta_pct.gt(EPS).sum());row['worst_year']=int(worst.year);row['worst_year_yield_delta_pct']=worst.yield_delta_pct
  row['annual_years_loss_over_5pct']=int(aq.yield_delta_pct.lt(-5-EPS).sum())
  row['I_increased']=row['I_delta_mm']>EPS;row['N_increased']=row['N_delta_kg_ha']>EPS
  records.append(row)
  for ar in aq.itertuples():annual_ref_rows.append(dict(site=r.site,regime=r.regime,seed=r.seed,reference_kind=reference_kind,reference_scenario=ref,year=ar.year,yield_delta_pct=ar.yield_delta_pct))
allref=pd.DataFrame(records)
g,f,ni,c=conditions(allref)
allref['yield_gain']=g;allref['yield_floor']=f;allref['no_input_increase']=ni;allref['yield_preserving_saving']=c
allref['benefit_union']=g|c
allref['gain_no_input_increase']=g&ni
allref['gain_no_input_no_flag']=g&ni&~allref.behavior_flag
allref['saving_no_flag']=c&~allref.behavior_flag
allref['all_conditions_union']=allref.gain_no_input_no_flag|allref.saving_no_flag
save(allref,'policies_240_reference_comparisons');save(pd.DataFrame(annual_ref_rows),'annual_2400_reference_comparisons')
primary_d=allref[allref.reference_kind.eq('primary')].copy();save(primary_d,'primary_policy_table_80')
save(primary_d[primary_d.all_conditions_union],'policies_satisfying_posthoc_conditions_NOT_recommendations')

def wilson(k,n):
 z=stats.norm.ppf(.975);p=k/n;den=1+z*z/n;center=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
 return max(0,center-half),min(1,center+half)
core=[];funnel=[]
for (kind,site,regime),q in allref.groupby(['reference_kind','site','regime']):
 lo,hi=wilson(int(q.benefit_union.sum()),len(q));best=q.loc[q.grain_yield_kg_ha.idxmax()]
 row=dict(reference_kind=kind,site=site,regime=regime,n=len(q),reference_scenario=q.reference_scenario.iloc[0],gain_count=int(q.yield_gain.sum()),saving_count=int(q.yield_preserving_saving.sum()),gain_saving_overlap=int((q.yield_gain&q.yield_preserving_saving).sum()),benefit_count=int(q.benefit_union.sum()),benefit_seed_fraction=q.benefit_union.mean(),wilson_low=lo,wilson_high=hi,benefit_with_I_increase=int((q.benefit_union&q.I_increased).sum()),benefit_with_N_increase=int((q.benefit_union&q.N_increased).sum()),benefit_with_behavior_flag=int((q.benefit_union&q.behavior_flag).sum()),gain_no_input_count=int(q.gain_no_input_increase.sum()),gain_final_count=int(q.gain_no_input_no_flag.sum()),saving_final_count=int(q.saving_no_flag.sum()),all_conditions_count=int(q.all_conditions_union.sum()),yield_delta_median_kg_ha=q.yield_delta_kg_ha.median(),yield_delta_min_kg_ha=q.yield_delta_kg_ha.min(),yield_delta_max_kg_ha=q.yield_delta_kg_ha.max(),best_minus_median_kg_ha=q.grain_yield_kg_ha.max()-q.grain_yield_kg_ha.median(),worst_seed_yield_kg_ha=q.grain_yield_kg_ha.min(),best_seed=int(best.seed),median_annual_wins=q.annual_yield_wins.median(),worst_annual_yield_delta_pct=q.worst_year_yield_delta_pct.min(),median_small_fraction=q.small_15mm_fraction.median(),median_frequency_ratio_expert=q.frequency_ratio_expert.median(),exact_fixed_count=int(q.fixed_full_sequence.sum()),modal_90pct_count=int(q.modal_sequence_year_fraction.ge(.9).sum()),median_modal_fraction=q.modal_sequence_year_fraction.median())
 core.append(row)
 for branch,stages in [('gain',[q.yield_gain,q.gain_no_input_increase,q.gain_no_input_no_flag]),('saving',[q.yield_floor,q.yield_preserving_saving,q.saving_no_flag])]:
  for stage,m in enumerate(stages):funnel.append(dict(reference_kind=kind,site=site,regime=regime,branch=branch,stage=stage,count=int(m.sum())))
core=pd.DataFrame(core);funnel=pd.DataFrame(funnel);save(core,'core_table_all_references_30');save(core[core.reference_kind.eq('primary')],'core_table_primary_10');save(funnel,'nested_funnels')
site_summary=[]
for site in SITES:
 q=primary_d[primary_d.site.eq(site)]
 site_summary.append(dict(site=site,reference_scenario=primary[site],n=16,gain=int(q.yield_gain.sum()),saving=int(q.yield_preserving_saving.sum()),benefit_union=int(q.benefit_union.sum()),union_with_any_input_increase=int((q.benefit_union&(q.I_increased|q.N_increased)).sum()),union_with_behavior_flag=int((q.benefit_union&q.behavior_flag).sum()),all_conditions=int(q.all_conditions_union.sum())))
site_summary=pd.DataFrame(site_summary);save(site_summary,'site_summary_5')

cor=[]
for site in SITES:
 for regime in REGIMES+['both']:
  q=primary_d[primary_d.site.eq(site)&(True if regime=='both' else primary_d.regime.eq(regime))]
  for metric in ['small_15mm_fraction','irrigation_events_per_year','frequency_ratio_expert','modal_sequence_year_fraction','total_irrigation_mm','total_n_kg_ha']:
   z=q[['yield_delta_pct',metric]].dropna()
   rho=stats.spearmanr(z.yield_delta_pct,z[metric]).statistic if z[metric].nunique()>1 else np.nan
   cor.append(dict(site=site,regime=regime,metric=metric,n_defined=len(z),spearman_rho=rho,interpretation='descriptive, no multiplicity-filtered p values; pooled routes may confound association'))
save(pd.DataFrame(cor),'yield_behavior_spearman_descriptive')
prior_ci=read(PREV/'weather_route_effects_seed_bootstrap.csv');welch=[]
for site in SITES:
 h=primary_d[(primary_d.site==site)&primary_d.regime.eq('historical')].grain_yield_kg_ha.to_numpy();x=primary_d[(primary_d.site==site)&primary_d.regime.eq('augmented')].grain_yield_kg_ha.to_numpy()
 vh=h.var(ddof=1)/8;vx=x.var(ddof=1)/8;se=np.sqrt(vh+vx);df=(vh+vx)**2/(vh**2/7+vx**2/7);half=stats.t.ppf(.975,df)*se;delta=x.mean()-h.mean()
 prev=prior_ci[(prior_ci.site==site)&prior_ci.metric.eq('grain_yield_kg_ha')].iloc[0]
 welch.append(dict(site=site,historical_mean=h.mean(),augmented_mean=x.mean(),difference=delta,welch_df=df,welch_low=delta-half,welch_high=delta+half,bootstrap_low=prev.ci_low,bootstrap_high=prev.ci_high,welch_low_relative_percent=100*(delta-half)/h.mean(),welch_high_relative_percent=100*(delta+half)/h.mean()))
welch=pd.DataFrame(welch);save(welch,'weather_yield_Welch_vs_bootstrap')
scan=[]
for gain in [0,.5,1,2,5]:
 for loss in [0,1,3,5,10]:
  for saving in [0,5,10,20]:
   for site in SITES:
    q=primary_d[primary_d.site.eq(site)];gm,fm,nm,cm=conditions(q,gain,loss,saving)
    scan.append(dict(site=site,gain_threshold_pct=gain,loss_tolerance_pct=loss,saving_threshold_pct=saving,gain_count=int(gm.sum()),saving_count=int(cm.sum()),benefit_union_count=int((gm|cm).sum()),gain_final_count=int((gm&nm&~q.behavior_flag.to_numpy()).sum()),saving_final_count=int((cm&~q.behavior_flag.to_numpy()).sum()),final_union_count=int(((gm&nm|cm)&~q.behavior_flag.to_numpy()).sum())))
scan=pd.DataFrame(scan);save(scan,'benefit_threshold_sensitivity_500')

# Figure contract: 5 numbered quantitative grids; fixed rules; all seeds; true reference scenarios.
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42,'axes.unicode_minus':False,'savefig.facecolor':'white'})
COLORS={'historical':'#4477AA','augmented':'#EE9944'};LABELS={'historical':'未增强','augmented':'增强'}
pdf=PdfPages(OUT/'第二轮核心表与图表.pdf')
def finish(fig,name):
 fig.savefig(OUT/'figures'/f'{name}.png',dpi=180,bbox_inches='tight');fig.savefig(OUT/'figures'/f'{name}.svg',bbox_inches='tight');pdf.savefig(fig,bbox_inches='tight');plt.close(fig)

fig,ax=plt.subplots(figsize=(14,5.6));ax.axis('off')
cp=core[core.reference_kind.eq('primary')].set_index(['site','regime']).reindex(pd.MultiIndex.from_product([SITES,REGIMES],names=['site','regime'])).reset_index()
cells=[]
for r in cp.itertuples():cells.append([r.site,LABELS[r.regime],r.gain_count,r.saving_count,r.benefit_count,f'{100*r.wilson_low:.0f}–{100*r.wilson_high:.0f}%',r.all_conditions_count,f'{r.yield_delta_median_kg_ha:+.0f}',f'{r.best_minus_median_kg_ha:.0f}',f'{r.median_annual_wins:.1f}'])
tb=ax.table(cellText=cells,colLabels=['站点','路线','增产型','保产节资型','并集 /8','并集比例95%区间','全条件 /8','中位产量差\nkg/ha','最好−中位\nkg/ha','年胜出数\n中位 /10'],cellLoc='center',loc='center',colWidths=[.055,.075,.07,.085,.07,.15,.085,.12,.11,.10])
tb.auto_set_font_size(False);tb.set_fontsize(9);tb.scale(1,2.15)
for (r,c),cell in tb.get_celld().items():
 cell.set_edgecolor('#dddddd')
 if r==0:cell.set_facecolor('#e5edf5');cell.set_text_props(weight='bold')
 elif r%2==0:cell.set_facecolor('#f5f5f5')
ax.set_title('1  收益、重复性与管理代价核心表',fontsize=16,pad=20)
fig.text(.5,.015,'主参照：专家与记录模板中十年均产较高的真实方案（LC为记录模板，其余为专家）。增产≥1%；保产容差5%、节资≥10%。\n两类可重叠，区间为条件性Wilson区间；“全条件”含不增加投入和无探索性操作标记，不是部署推荐。',ha='center',fontsize=9)
finish(fig,'fig1_core_table')

fig,axs=plt.subplots(1,2,figsize=(13,6.5),sharey=True)
groups=[(s,r) for s in SITES for r in REGIMES];ys=np.arange(10)
for ax,branch,title in zip(axs,['gain','saving'],['增产路径：产量≥主参照的101%','保产节资路径：产量≥主参照的95%']):
 for stage,marker,col,label in [(0,'o','#a8b8c8','产量条件'),(1,'s','#4477AA','再检查水氮投入'),(2,'D','#AA6655','再检查操作标记')]:
  vals=[int(funnel[(funnel.reference_kind=='primary')&(funnel.site==s)&(funnel.regime==r)&(funnel.branch==branch)&(funnel.stage==stage)]['count'].iloc[0]) for s,r in groups]
  ax.scatter(vals,ys+(stage-1)*.16,c=col,marker=marker,label=label,s=45)
 ax.set_title(title);ax.set_xlim(-.3,8.6);ax.set_xticks(range(9));ax.set_xlabel('策略数（每组8个seed）');ax.set_yticks(ys,[s+' '+LABELS[r] for s,r in groups]);ax.grid(axis='x',alpha=.2)
axs[0].invert_yaxis()
axs[1].legend(loc='lower right',fontsize=9);fig.suptitle('2  加入投入与操作信息后，集合如何缩小',fontsize=16,y=1.02)
fig.text(.5,-.025,'增产分支第二步要求两投入不增加；节资分支第二步要求两投入不增加且至少一项减少10%。第三步是探索性标记，不等于田间可行性。',ha='center',fontsize=9)
fig.tight_layout();finish(fig,'fig2_two_branch_funnels')

fig,axs=plt.subplots(1,2,figsize=(13,6),sharey=True)
for ax,metric,title in zip(axs,['annual_yield_wins','worst_year_yield_delta_pct'],['每个策略十年中产量高于主参照的年数','每个策略最差年份的相对产量差（%）']):
 for j,(s,r) in enumerate(groups):
  q=primary_d[(primary_d.site==s)&(primary_d.regime==r)].sort_values('seed');ax.scatter(q[metric],j+np.linspace(-.12,.12,8),c=COLORS[r],s=28,alpha=.8)
 ax.set_yticks(ys,[s+' '+LABELS[r] for s,r in groups]);ax.set_title(title);ax.grid(axis='x',alpha=.2)
axs[0].set_xticks(range(0,11,2));axs[0].invert_yaxis();axs[1].axvline(-5,c='gray',ls=':',lw=1)
fig.suptitle('3  十年均值之外的年度一致性',fontsize=16,y=1.02);fig.text(.5,-.02,'每点为一个seed；年份为同一策略的重复条件，不是新增训练样本。右图为最差年度，不是置信区间。',ha='center',fontsize=9)
fig.tight_layout();finish(fig,'fig3_annual_reliability')

fig,axs=plt.subplots(1,2,figsize=(13,5.6),sharey=True)
for j,(s,r) in enumerate(groups):
 q=primary_d[(primary_d.site==s)&(primary_d.regime==r)]
 axs[0].scatter(q.modal_sequence_year_fraction*100,j+np.linspace(-.12,.12,8),c=COLORS[r],s=28)
 v=pd.DataFrame(diversity);v=v[(v.site==s)&(v.regime==r)].iloc[0]
 axs[1].barh(j,v.unique_tested_ten_year_behaviors,color=COLORS[r],alpha=.8);axs[1].text(v.unique_tested_ten_year_behaviors+.1,j,str(v.unique_tested_ten_year_behaviors),va='center')
for ax in axs:ax.set_yticks(ys,[s+' '+LABELS[r] for s,r in groups]);ax.grid(axis='x',alpha=.2)
axs[0].invert_yaxis();axs[0].set_xlim(0,105);axs[0].set_xlabel('最常见完整操作序列出现的年份比例（%）');axs[1].set_xlim(0,9);axs[1].set_xlabel('8次训练产生的不同十年测试操作数')
fig.suptitle('4  训练重复数与测试行为多样性分开报告',fontsize=16,y=1.02);fig.text(.5,-.02,'操作重复不等于模型相同或训练不独立；只描述这十个验证年的行为，不证明策略函数等价或天气响应。',ha='center',fontsize=9)
fig.tight_layout();finish(fig,'fig4_behavior_repetition')

fig,axs=plt.subplots(1,2,figsize=(13,5.5))
for site,col in zip(SITES,['#4477AA','#EE9944','#228833','#AA3377','#777777']):
 q=scan[(scan.site==site)&scan.gain_threshold_pct.eq(1)&scan.saving_threshold_pct.eq(10)].sort_values('loss_tolerance_pct')
 axs[0].plot(q.loss_tolerance_pct,q.saving_count,marker='o',label=site,c=col);axs[0].plot(q.loss_tolerance_pct,q.saving_final_count,ls='--',marker='.',c=col)
 axs[1].plot(q.loss_tolerance_pct,q.final_union_count,marker='o',label=site,c=col)
axs[0].set_title('保产节资：实线为收益数，虚线再加操作标记');axs[1].set_title('两类合并、投入不增加且无操作标记')
for ax in axs:ax.set_xlabel('允许的十年均产损失（%）');ax.set_ylabel('策略数（每站16个）');ax.set_xticks([0,1,3,5,10]);ax.grid(alpha=.2);ax.legend(fontsize=9)
fig.suptitle('5  工作门槛的敏感性，不据此挑选最有利标准',fontsize=16,y=1.02);fig.text(.5,-.02,'固定节资参考10%、增产参考1%；完整CSV另含增产0–5%、产量容差0–10%、节资0–20%组合。',ha='center',fontsize=9)
fig.tight_layout();finish(fig,'fig5_threshold_sensitivity')
pdf.close()

summary={'rules_sha256':RULE_HASH,'policies':80,'model_hashes_distinct':int(mc.sha256.nunique()),'model_hash_matches':int(mc.manifest_matches.sum()),'unique_behaviors_summed_within_site':int(pd.DataFrame(diversity).query("regime=='both'").unique_tested_ten_year_behaviors.sum()),'gain_primary':int(primary_d.yield_gain.sum()),'saving_primary':int(primary_d.yield_preserving_saving.sum()),'overlap_primary':int((primary_d.yield_gain&primary_d.yield_preserving_saving).sum()),'benefit_union_primary':int(primary_d.benefit_union.sum()),'final_conditions_primary':int(primary_d.all_conditions_union.sum()),'modal_at_least_90pct':int(primary_d.modal_sequence_year_fraction.ge(.9).sum()),'exactly_fixed':int(primary_d.modal_sequence_year_fraction.eq(1).sum()),'no_training':True,'no_DSSAT':True,'no_model_deserialization':True,'input_version':'2V02','runtime':sys.executable}
(OUT/'key_numbers.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'input_sha256.json').write_text(json.dumps(inputs,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'figure_contract.md').write_text('Python/matplotlib continuation of project workflow. Five quantitative grids: fixed-rule core table, nested branch counts, within-policy yearly consistency, behavior diversity, threshold sensitivity. Chinese presentation labels, all seeds retained. PNG/SVG and 5-page PDF. Conditional Wilson/Welch intervals; years not iid. No multi-site pooled augmentation effect. No scientific conclusion from an arbitrary pass threshold.\n',encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False));print(site_summary.to_string(index=False));print(welch[['site','difference','welch_low','welch_high']].to_string(index=False));print(primary_d[primary_d.all_conditions_union][KEY+['yield_delta_pct','I_delta_mm','N_delta_kg_ha']].to_string(index=False))
