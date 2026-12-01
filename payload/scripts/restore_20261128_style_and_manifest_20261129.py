from pathlib import Path
import json,shutil,hashlib,sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
from PIL import Image
R=Path(__file__).resolve().parents[1];B=R/'results/top8_all_four_three_sets_20261128';FD=R/'forecast_desk/all_four_top8_rain7_20261128'
O=R/'results/selected_20261128_delivery_index_20261129';O.mkdir(exist_ok=True)
backup=R/'backups/selected_20261128_style_20261129';backup.mkdir(exist_ok=True)
case=B/'case_year_panels_2023';scatter=R/'results/seed_sensitivity_all_four_top8_20261129'
refs=pd.read_csv(R/'results/five_site_selected_policy_comparison/all_four_top8_rain7_20261128/checkpoint_sources_and_events.csv');prev=pd.read_csv(R/'results/five_site_selected_policy_comparison/top8_rain7_20261127/checkpoint_sources_and_events.csv')
def host(p):
 s=str(p).replace('\\','/').replace('/workspaces/gym-dssat-pdi/','');return R/s
def save_backup(p):
 dest=backup/p.relative_to(R);dest.parent.mkdir(parents=True,exist_ok=True)
 if p.exists() and not dest.exists():shutil.copy2(p,dest)
important=[*case.glob('*.csv'),FD/'paired_metrics.csv',B/'selected_models.csv',B/'selected_representatives.csv']
before={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in important}
for p in [*case.glob('*.png'),*case.glob('*.pdf'),FD/'index.html',*FD.glob('*/*.png'),*FD.glob('*/*.pdf'),*FD.glob('*/*.svg')]:save_backup(p)
# Reuse validated compact template, suppress its redundant data write.
preview=(R/'scripts/preview_compact_seven_panels_20261129.py').read_text(encoding='utf-8-sig')
preview=preview.replace("R/'results/all_models_best_checkpoint_three_sets_20261129'","R/'results/top8_all_four_three_sets_20261128'")
preview=preview.replace("out=B/'revision_fq2018_layout_stability/compact_preview'","out=B/'case_year_panels_2023'")
preview=preview.replace("code=code.replace('figsize=(11,11.8)'", "code=code.replace('    data.to_csv(out/f\"{site}_{year}_daily.csv\",index=False)','    pass')\ncode=code.replace('figsize=(11,11.8)'")
case_order="labels={k:labels[k] for k in ['R3','PPO','A2C','DQN','official_extension_expert','recorded_farmer_template','dssat_auto_external_n']}\nfor site, record in selected.iterrows():"
preview=preview.replace("exec(compile(code,'compact_preview'", "code=code.replace('for site, record in selected.iterrows():',"+repr(case_order)+")\nexec(compile(code,'compact_preview'")
exec(compile(preview,'restored_case_style','exec'),dict(__file__=str(R/'scripts/preview_compact_seven_panels_20261129.py'),__name__='__main__',B=B))
# Original model identity and forecast results; redraw only.
paired=pd.read_csv(FD/'paired_metrics.csv');run_records=[]
for row in refs.itertuples():
 site,method=row.site,row.method;run=R/'five_site_masked_r3_forecast/runs_all_four_top8_rain7_20261128'/method/site/'smoke'
 same=prev[(prev.site==site)&(prev.method==method)&(prev.seed==row.seed)&(prev.step==row.step)]
 old=R/'five_site_masked_r3_forecast/runs_top8_rain7_20261127'/method/site/'smoke'
 if len(same)==1 and all((old/a/'replay.ok').exists() for a in ['control','skip']):run=old
 base=pd.read_csv(host(row.source));base['date']=pd.to_datetime(base.date,format='mixed')
 val=pd.read_csv(next((run/'skip').rglob('validation.csv'))).query('year==2023').iloc[0]
 new=pd.read_csv(host(val.daily_csv_path));logs=json.loads((run/'skip/decisions.json').read_text());logs=[x for x in logs if x['date'].startswith('2023-')]
 assert len(logs)==len(new);dates=pd.to_datetime([x['date'] for x in logs]);p=paired[(paired.site==site)&(paired.method==method)].iloc[0]
 assert int(p.seed)==row.seed and int(p.step)==row.step
 assert abs(new.safe_action_amir.sum()-p.irrigation_after)<1e-6 and abs(new.safe_action_anfer.sum()-p.n_after)<1e-6
 fig,axs=plt.subplots(2,1,figsize=(11,4.5),sharex=True)
 for k,(ax,data,days,label,cols) in enumerate(zip(axs,[base,new],[base.date,dates],['Original frozen policy','Seven-day rain-rule assisted'],[('irrigation_executed_mm','nitrogen_executed_kg_ha','water_stress_index_wspd','nitrogen_stress_index_nstd'),('safe_action_amir','safe_action_anfer','swfac','nstres')])):
  irrigation,nitrogen,water,ns=[pd.to_numeric(data[c]).to_numpy() for c in cols]
  ax.bar(base.date,base.rainfall_mm,color='#c1dbe8',width=.8);ax.vlines(days,0,irrigation,color='#b43d31')
  ax.set(ylabel='Water (mm)',ylim=(0,max(50,base.rainfall_mm.max()*1.1)))
  ax.text(.012,.94,f'({chr(97+k)}) {label} | I {sum(irrigation):g} mm, N {sum(nitrogen):g} kg/ha',transform=ax.transAxes,va='top',fontsize=9,bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=1.2))
  na=ax.twinx();na.vlines(days,0,nitrogen,color='#50722d');na.set(ylabel='N (kg/ha)',ylim=(0,max(135,float(max(nitrogen))*1.1)));na.spines['right'].set_visible(True)
  sa=ax.twinx();sa.spines['right'].set_position(('outward',48));sa.spines['right'].set_visible(True);sa.plot(days,water,color='#15668b',lw=.9);sa.plot(days,ns,color='#80548e',ls='--',lw=.9);sa.set(ylabel='Stress',ylim=(0,1))
 start=min(base.date.min(),dates.min()).normalize();end=max(base.date.max(),dates.max()).normalize();axs[-1].set_xticks(pd.date_range(start,end,freq='10D'));axs[-1].xaxis.set_major_formatter(md.DateFormatter('%m-%d'));plt.setp(axs[-1].get_xticklabels(),rotation=35,ha='right')
 fig.suptitle(f'{site} | {method} | 2023 | seed {row.seed}, {row.step} steps\nLight blue: rain   Red: irrigation   Green: N   Blue: water stress   Purple: N stress',fontsize=11)
 fig.subplots_adjust(left=.08,right=.83,bottom=.14,top=.84,hspace=.14)
 dest=FD/f'097_{site}_{method}_2023';dest.mkdir(exist_ok=True)
 for ext in ['png','pdf','svg']:fig.savefig(dest/f'{site}_{method}_2023_original_vs_rain_rule.{ext}',dpi=220)
 plt.close(fig);run_records.append(dict(site=site,method=method,seed=row.seed,step=row.step,run=str(run.relative_to(R)),source=row.source))
# Annual/scatter cohort manifest: latest final-checkpoint Top8, PPO original policy registry.
models=pd.read_csv(B/'selected_models.csv');models['role']='annual_and_scatter';models['regime']=''
top=pd.read_csv(R/'results/ppo_top8_expert_paired_2014_2023.csv')[['site','regime','seed']].drop_duplicates()
reg=pd.read_csv(R/'results/all_seed_diagnosis_075_20261029_attempt02/historical_augmented_model_identity_80.csv');ppo=top.merge(reg,on=['site','regime','seed'],validate='one_to_one').assign(method='PPO',step=100000,role='annual_and_scatter').rename(columns={'matched_path':'model'})
cohort=pd.concat([models,ppo],ignore_index=True);cohort.to_csv(O/'annual_scatter_160_policies.csv',index=False)
scatter_keys=pd.read_csv(scatter/'seed_metrics.csv',keep_default_na=False);scatter_keys.method=scatter_keys.method.replace({'PPO Top 8':'PPO'})
assert set(zip(cohort.site,cohort.method,cohort.regime,cohort.seed))==set(zip(scatter_keys.site,scatter_keys.method,scatter_keys.regime,scatter_keys.seed))
representatives=refs.copy();representatives['role']='2023_case_and_forecast';representatives['model']=[json.loads((host(x)/'season.json').read_text())['model'] if (host(x)/'season.json').exists() else json.loads((host(x).parent/'season.json').read_text())['model'] for x in representatives.source]
representatives.to_csv(O/'case_forecast_20_representatives.csv',index=False);pd.DataFrame(run_records).to_csv(O/'forecast_replay_sources.csv',index=False)
summary=[]
for (method,site),g in cohort.groupby(['method','site']):summary.append(dict(site=site,method=method,seeds='; '.join(f'{r.regime+":" if r.regime else ""}{int(r.seed)}' for r in g.itertuples()),steps='; '.join(map(str,sorted(g.step.unique())))))
pd.DataFrame(summary).to_csv(O/'seed_checkpoint_summary.csv',index=False)
after={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in important};assert before==after
for p in [*case.glob('*.png'),*FD.glob('*/*.png')]:
 with Image.open(p) as im:im.verify()
(O/'audit.json').write_text(json.dumps(dict(status='PASS',case_figures=5,forecast_figures=20,data_and_selection_hashes_unchanged=True,scatter_cohort_matches=True,backup=str(backup.relative_to(R))),indent=2),encoding='utf-8')
print('DONE',O)
