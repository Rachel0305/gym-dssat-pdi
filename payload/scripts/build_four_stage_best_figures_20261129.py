from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
R=Path(__file__).resolve().parents[1];B=R/'results/all_models_best_checkpoint_three_sets_20261129';q=pd.read_csv(B/'four_stage_candidates.csv',keep_default_na=False)
root=R/'results/five_site_selected_policy_comparison';sites=['YC','LC','FQ','SY','HL'];methods=['R3','PPO','A2C','DQN'];annual=[];events=[]
for r in q.itertuples():
 for year in range(2014,2024):
  if r.site=='FQ' and year==2018:continue
  p=B/'replays'/r.policy_id/str(year);v=json.loads((p/'season.json').read_text());v.update(policy_id=r.policy_id,regime=r.regime,stage=r.stage)
  d=pd.read_csv(p/'daily.csv');assert abs(d.irrigation_executed_mm.sum()-v['irrigation_mm'])<.01 and abs(d.nitrogen_executed_kg_ha.sum()-v['nitrogen_kg_ha'])<.01
  v.update(irrigation_events=int(d.irrigation_executed_mm.gt(0).sum()),fertilization_events=int(d.nitrogen_executed_kg_ha.gt(0).sum()));annual.append(v)
a=pd.DataFrame(annual);a['PFP_N']=a.PFP_N_kg_kg;a['score']=.158*a.yield_kg_ha-1.1*a.irrigation_mm-.79*a.nitrogen_kg_ha
ref=pd.read_csv(R/'results/seed_sensitivity_all_four_top8_20261129/annual_inputs.csv',keep_default_na=False).query("method=='Expert'").copy()
for c in ['yield_kg_ha','irrigation_mm','nitrogen_kg_ha','PFP_N','WP_ET_kg_m3','score']:ref[c]=pd.to_numeric(ref[c],errors='coerce')
ex=ref.groupby('site')[['yield_kg_ha','irrigation_mm','nitrogen_kg_ha']].mean().add_prefix('expert_')
metrics=['yield_kg_ha','irrigation_mm','nitrogen_kg_ha','WP_ET_kg_m3','PFP_N','score','irrigation_events','fertilization_events']
s=a.groupby('policy_id')[metrics].mean().reset_index().merge(q,on='policy_id',validate='one_to_one').merge(ex,on='site',validate='many_to_one')
s['expert_pass']=(s.yield_kg_ha>=s.expert_yield_kg_ha)&(s.irrigation_mm<=s.expert_irrigation_mm+1e-6)&(s.nitrogen_kg_ha<=s.expert_nitrogen_kg_ha+1e-6)
s['input_cost']=1.1*s.irrigation_mm+.79*s.nitrogen_kg_ha
order=['expert_pass','yield_kg_ha','input_cost','step','regime','seed'];asc=[False,False,True,True,True,True]
s=s.sort_values(order,ascending=asc);best=s.drop_duplicates(['method','site','regime','seed']).copy();best['rank']=best.groupby(['method','site']).cumcount()+1
top=best[best['rank']<=8].copy();representatives=top[top['rank']==1].copy();assert len(top)==160 and len(representatives)==20
for name,d in [('all_checkpoints_ranked',s),('best_checkpoint_each_seed',best),('selected_top8',top),('representative_policies',representatives)]:d.to_csv(B/(name+'.csv'),index=False)
a.to_csv(B/'all_candidate_annual_metrics.csv',index=False)
chosen=a[a.policy_id.isin(top.policy_id)].copy();chosen.to_csv(B/'selected_annual_metrics.csv',index=False)
# Nine scatter/mean/SD panels using the original template plot code.
out=B/'seed_sensitivity';out.mkdir(exist_ok=True);keys=['site','method','regime','seed']
chosen['zero_n_years']=chosen.nitrogen_kg_ha.eq(0);chosen['zero_water_n_years']=chosen.zero_n_years&chosen.irrigation_mm.eq(0)
g=chosen.groupby(keys);seed=g[metrics].mean().join(g[['zero_n_years','zero_water_n_years']].sum()).join(g.PFP_N.count().rename('PFP_N_valid_years')).reset_index()
old_events=pd.read_csv(R/'results/seed_sensitivity_ppo_top8_20261120/event_counts_annual.csv',keep_default_na=False);old_events=old_events[old_events.method.eq('Expert')&~(old_events.site.eq('FQ')&old_events.year.eq(2018))]
excounts=old_events.groupby('site')[['irrigation_events','fertilization_events']].mean();expert=ref.groupby('site')[['yield_kg_ha','irrigation_mm','nitrogen_kg_ha','WP_ET_kg_m3','PFP_N','score']].mean().join(excounts)
expert['method']='Expert';expert['regime']='';expert['seed']=0
for m in ['yield_kg_ha','score']:seed[m+'_delta_expert']=seed[m]-seed.site.map(expert[m])
# Template internal name PPO Top 8, displayed as PPO.
seed.method=seed.method.replace({'PPO':'PPO Top 8'});methods_plot=['R3','PPO Top 8','A2C','DQN'];data=pd.concat([seed,expert.reset_index()],ignore_index=True)
seed.to_csv(out/'seed_metrics.csv',index=False);expert.to_csv(out/'expert_reference.csv');data.to_csv(out/'frequency_efficiency_by_seed.csv',index=False)
cost=data.copy();cost['input_cost']=1.1*cost.irrigation_mm+.79*cost.nitrogen_kg_ha;cost.to_csv(out/'input_cost_by_seed.csv',index=False)
for name in ['analyze_seed_sensitivity_ppo_top8_20261120.py','plot_seed_frequency_efficiency.py','plot_seed_input_amounts.py','plot_seed_input_cost_saving_mean_sd_20261120.py']:
 code=(R/'scripts'/name).read_text(encoding='utf-8-sig').replace('SAC','DQN')
 if name.startswith('analyze_'):code=code[code.index('colors ='):];code=code[:code.index('print(seed.groupby')]
 elif name=='plot_seed_frequency_efficiency.py':code=code[code.index('methods=['):]
 else:
  code=code.replace('out=root/"results/seed_sensitivity_ppo_top8_20261120"','out=target_output').replace('out = Path(__file__).resolve().parents[1] / "results/seed_sensitivity_ppo_top8_20261120"','out = target_output')
 exec(compile(code,name,'exec'),dict(__file__=str(R/'scripts'/name),target_output=out,out=out,data=data,seed=seed,expert=expert,methods=methods_plot,sites=sites,pd=pd,np=np,plt=plt,Line2D=Line2D));plt.close('all')
assert len(list(out.glob('*.png')))==9 and len(list(out.glob('*.pdf')))==9
# Ten-year per-metric panels use the same single representative as the 2023 panel.
out=B/'annual_site_panels';out.mkdir(exist_ok=True)
means=pd.concat([a[a.policy_id.isin(representatives.policy_id)],ref],ignore_index=True);means['policies']=1;means['PFP_N_valid']=means.PFP_N.notna().astype(int)
means.to_csv(out/'annual_case_policy_metrics.csv',index=False)
climate=pd.read_csv(root/'annual_site_panels_multiseed_expert_gray/all_sites_annual_climate.csv');cols=['yield_kg_ha','irrigation_mm','nitrogen_kg_ha','WP_ET_kg_m3','PFP_N']
src=(R/'scripts/plot_annual_site_multiseed.py').read_text(encoding='utf-8-sig');code=src[src.index('labels='):].replace('PPO Top 8','PPO').replace('"SAC"','"DQN"')
code=code.replace('zip(axes.flat,cols,labels)','zip(list(axes.flat)[1:],cols,labels)').replace('chr(97+ix)','chr(98+ix)').replace('ax=axes.flat[5]','ax=axes.flat[0]').replace('"(f)"','"(a)"')
code=code.replace('fig.legend(*axes.flat[0].get_legend_handles_labels(),','fig.legend(*axes.flat[1].get_legend_handles_labels(),')
code=code.replace('Annual means across selected policy runs','Best four-stage representative policy').replace('PFP_N uses positive-N seeds; crosses below the axis indicate all seeds applied zero N.','FQ 2018 omitted for all policies; crosses indicate zero N.')
code=code.replace('fig.tight_layout(rect=(0,.07,1,.9))','fig.subplots_adjust(left=.09,right=.96,bottom=.10,top=.88,wspace=.40,hspace=.20)')
code=code.replace('fig.savefig(path,dpi=170)','fig.savefig(path,dpi=170)\n fig.savefig(path.with_suffix(".pdf"))')
exec(compile(code,'annual_template','exec'),dict(globals()))
assert len(list(out.glob('*.png')))==5
# Seven scenarios: four representatives plus unchanged Expert/Farmer/DSSAT-auto.
case=B/'case_year_panels_2023';case.mkdir(exist_ok=True);template=root/'case_year_panels_seven_scenarios_2023_yc_sac_final'
fields=['date','rainfall_mm','irrigation_executed_mm','nitrogen_executed_kg_ha','water_stress_index_wspd','nitrogen_stress_index_nstd','soil_water_mm','policy']
for site in sites:
 base=pd.read_csv(template/f'{site}_2023_daily.csv',keep_default_na=False);parts=[base[~base.policy.isin(['R3','PPO','A2C','SAC','DQN'])][fields]]
 for r in representatives[representatives.site==site].itertuples():
  daily=pd.read_csv(B/'replays'/r.policy_id/'2023/daily.csv').assign(policy=r.method);parts.append(daily[fields])
 pd.concat(parts,ignore_index=True).to_csv(case/f'{site}_2023_daily.csv',index=False)
code=(R/'scripts/plot_current_case_year_panels.py').read_text(encoding='utf-8-sig').split('annual=root/')[0]
code=code.replace('source=root/"sac_case_selection"','source=target_case').replace('out=root/"case_year_panels_no_dqn_null"','out=target_case').replace('selected=pd.read_csv(source/"sac_selected.csv").set_index("site")',"selected=pd.DataFrame({'site':sites,'year':[2023]*5}).set_index('site')").replace('"SAC":"SAC"','"DQN":"DQN"')
code=code.replace('fig.savefig(path,dpi=150)','fig.savefig(path,dpi=150)\n    fig.savefig(path.with_suffix(".pdf"))')
exec(compile(code,'case_template','exec'),dict(globals(),target_case=case))
assert len(list(case.glob('*.png')))==5
for p in [*case.glob('*.png'),*(B/'annual_site_panels').glob('*.png'),*(B/'seed_sensitivity').glob('*.png')]:
 with Image.open(p) as im:im.verify()
audit=dict(status='complete',candidate_policies=len(q),candidate_seasons=len(a),selected_policies=len(top),representatives=20,annual_figures=5,seven_scenario_figures=5,scatter_figures=9,qualified_selected=top.groupby(['method','site']).expert_pass.sum().reset_index().to_dict('records'))
(B/'delivery_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');print('ALL THREE SETS COMPLETE',flush=True)
