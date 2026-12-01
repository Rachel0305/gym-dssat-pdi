"""Read-only audit for the original presentation's frozen 233 screen."""
from pathlib import Path
import sys,json,re,hashlib
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import screen_five_site_ppo_233 as old
OUT=ROOT/'results/ppt_results_update_064'
OUT.mkdir(exist_ok=True)
frames=[pd.read_csv(ROOT/'results/five_site_strategy_screen_233/all_48_strategy_screen.csv'),pd.read_csv(ROOT/'results/sylc_augmented_strategy_screen_061/all_16_seed_screen.csv')]
f=pd.concat(frames,ignore_index=True)
f.regime=f.regime.replace({'wgen':'augmented','wgen_004_05':'augmented','external_weather_059':'augmented'})
extras=[]
for site in ['FQ','YC']:
 for seed in range(8):
  if site=='FQ':
   path=ROOT/f'results/hl_fq_8seed_cross_site/055_03_five_scenario/FQ/best_seed_seed{seed}/tables/fq_seed{seed}_five_scenario_management_events.csv'
   d=pd.read_csv(path);d=d[d.scenario.eq(f'ppo_seed_{seed}')]
   cols=['irrigation_executed_mm','nitrogen_executed_kg_ha']
  else:
   path=ROOT/f'results/version2_yc_wp_et_063_attempt002/historical/seed{seed}/frozen_formal_step_rows.csv'
   d=pd.read_csv(path,usecols=['evaluation_weather_year','dap','irrigation_action_mm','fertilizer_action_kgN_ha']).rename(columns={'evaluation_weather_year':'year'})
   cols=['irrigation_action_mm','fertilizer_action_kgN_ha']
   d=d[(d[cols[0]]>0)|(d[cols[1]]>0)].copy()
  extras.append(dict(site=site,regime='historical',seed=seed,source=str(path.relative_to(ROOT)),**old.actions(d,*cols)))
f=pd.concat([f,pd.DataFrame(extras)],ignore_index=True)
assert len(f)==80 and not f.duplicated(['site','regime','seed']).any()
means=pd.read_csv(ROOT/'1V01/deliverables/seed_means.csv')
ren={'grain_yield_kg_ha':'yield_kg_ha','total_irrigation_mm':'irrigation_mm','total_n_kg_ha':'nitrogen_kg_ha','WP_ET_kg_m3':'WP_ET'}
for idx,row in f.iterrows():
 m=means[(means.site==row.site)&(means.regime==row.regime)&(means.seed==row.seed)].iloc[0]
 for src,dst in {**ren,'PFP_N':'PFP_N'}.items():f.at[idx,dst]=m[src]
anchors={'SY':('historical',0),'LC':('historical',0),'HL':('historical',5),'YC':('augmented',5),'FQ':('augmented',4)}
def screen(frame,small=2/3,count=1.5,baselines=None):
 result=frame.copy()
 for idx,r in result.iterrows():
  best,ey,ei,en,ec=(baselines or {}) .get(r.site,old.conventional(r.site))
  a=frame[(frame.site==r.site)&(frame.regime==anchors[r.site][0])&(frame.seed==anchors[r.site][1])].iloc[0]
  y,i,n=r.yield_kg_ha,r.irrigation_mm,r.nitrogen_kg_ha
  cap=i<=1.1*ei and n<=1.1*en
  top=y>=best and cap and (i<ei or n<en)
  conserve=y>=.95*best and cap and (i<=.9*ei or n<=.9*en)
  route='top_yield' if top else 'conservation' if conserve else 'none'
  op=r.irrigation_events_per_year<=count*ec and r.small_15mm_fraction<=small
  temp=r.site=='YC' or r.distinct_action_schedules>=2
  mat=y>=a.yield_kg_ha or i<=.9*a.irrigation_mm or n<=.9*a.nitrogen_kg_ha
  vals=dict(best_conventional_yield=best,expert_yield=ey,expert_irrigation=ei,expert_nitrogen=en,expert_irrigation_events_per_year=ec,yield_resource_route=route,operation_gate=op,temporal_gate=temp,anchor_materiality_gate=mat,provisional_pass=bool(route!='none' and op and temp and mat),failure_reasons=';'.join(k for k,v in [('yield_resource',route!='none'),('operations',op),('fixed_10_year_schedule',temp),('no_material_gain_vs_anchor',mat)] if not v))
  for k,v in vals.items():result.at[idx,k]=v
 return result
v1=screen(f);v1.to_csv(OUT/'all_80_frozen_reference_screen.csv',index=False,encoding='utf-8-sig')
v1[v1.provisional_pass].to_csv(OUT/'passed_seeds_frozen_reference.csv',index=False,encoding='utf-8-sig')
# Revised endpoints are reported separately from the frozen reference screen.
v2=pd.read_csv(ROOT/'2V02/deliverables/seed_means.csv')
v2.to_csv(OUT/'current_2V02_seed_means.csv',index=False,encoding='utf-8-sig')
pairs=v2.pivot(index=['site','seed'],columns='regime',values=list(ren))
rows=[]
for site in ['SY','LC','HL','YC','FQ']:
 h=v2[(v2.site==site)&(v2.regime=='historical')];a=v2[(v2.site==site)&(v2.regime=='augmented')]
 r={'site':site,'paired_yield_gain_seeds':int((a.sort_values('seed').grain_yield_kg_ha.to_numpy()>h.sort_values('seed').grain_yield_kg_ha.to_numpy()).sum())}
 for k in list(ren)+['PFP_N']:
  r['historical_'+k]=h[k].mean();r['augmented_'+k]=a[k].mean();r['delta_'+k]=a[k].mean()-h[k].mean()
 rows.append(r)
pd.DataFrame(rows).to_csv(OUT/'current_2V02_cohort_comparison.csv',index=False,encoding='utf-8-sig')
corrected=[]
for regime in ['historical','augmented']:
 for seed in range(8):
  prior=f[(f.site=='FQ')&(f.regime==regime)&(f.seed==seed)].iloc[0]
  e=pd.read_csv(ROOT/prior.source);e=e[(e.scenario==f'ppo_seed_{seed}')&(e.year!=2018)].copy()
  if regime=='augmented':path=ROOT/f'results/fqa_wgen_052_corrected2018_231/seed_{seed:02d}/corrected2018_daily.csv'
  else:
   base='results/hl_fq_8seed_cross_site/055_03_native_auto_corrected2018/replays/FQ' if seed<7 else 'results/version2_fq_seed7_corrected2018_063'
   path=ROOT/f'{base}/seed{seed}/corrected2018_ppo_daily.csv'
  d=pd.read_csv(path);cols=['irrigation_executed_mm','nitrogen_executed_kg_ha'];d=d[(d[cols[0]]>0)|(d[cols[1]]>0)]
  e=pd.concat([e,d],ignore_index=True)
  corrected.append(dict(site='FQ',regime=regime,seed=seed,**old.actions(e,*cols),corrected_2018_source=str(path.relative_to(ROOT))))
pd.DataFrame(corrected).to_csv(OUT/'fq_corrected_operations_diagnostic.csv',index=False,encoding='utf-8-sig')
audit={'strategies':80,'frozen_reference_pass':int(v1.provisional_pass.sum()),'sensitivity_small_half':int(screen(f,small=.5).provisional_pass.sum()),'sensitivity_count_one':int(screen(f,count=1).provisional_pass.sum()),'scope':'Full 80-policy 1V01 endpoint screen using unchanged 233 frozen controls and anchors; current 2V02 metrics separately reported. FQ corrected AUTO+external-N 2018 comparator has not been replayed; no claim of a fully revised five-scenario FQ screen.','source_ppt_sha256':hashlib.sha256((ROOT/'references/组会-6-1012.pptx').read_bytes()).hexdigest(),'no_training':True}
(OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print(v1[v1.provisional_pass][['site','regime','seed']].to_string(index=False));print(json.dumps(audit,ensure_ascii=False));print(pd.DataFrame(rows)[['site','paired_yield_gain_seeds','delta_grain_yield_kg_ha','delta_total_irrigation_mm','delta_total_n_kg_ha']].to_string(index=False))
