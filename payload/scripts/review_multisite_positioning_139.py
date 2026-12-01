from pathlib import Path
import pandas as pd,numpy as np,json,zipfile,hashlib
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/multisite_ppo_positioning_139_20261101';OUT.mkdir(exist_ok=True)
r=pd.read_csv(ROOT/'2V02/MODEL_REGISTRY.csv');rows=[]
keys=['learning_rate','gamma','gae_lambda','ent_coef','batch_size','n_steps','n_epochs','vf_coef','max_grad_norm','normalize_advantage','num_timesteps']
for _,row in r.iterrows():
 p=ROOT/row.model_path
 if not p.exists():p=ROOT/'2V02'/row.model_path
 if not p.exists():continue
 with zipfile.ZipFile(p) as z:
  d=json.loads(z.read('data'));info=z.read('system_info.txt').decode() if 'system_info.txt' in z.namelist() else ''
  record={k:d.get(k) for k in keys}
  record.update(site=row.site,regime=row.regime,seed=int(row.seed),path=str(p.relative_to(ROOT)),policy_kwargs=json.dumps(d.get('policy_kwargs'),ensure_ascii=False),clip_range=str(d.get('clip_range',{}).get('value_schedule')),observation_dim=d.get('observation_space',{}).get('_shape'),action_n=d.get('action_space',{}).get('n'),policy_module=d.get('policy_class',{}).get('__module__'),sb3_version=next((x.split(': ',1)[1] for x in info.splitlines() if 'Stable-Baselines3:' in x),'unknown'),data_sha256=hashlib.sha256(z.read('data')).hexdigest())
  rows.append(record)
m=pd.DataFrame(rows);m.to_csv(OUT/'checkpoint_metadata_audit.csv',index=False)
print('METADATA',len(m))
for key in keys+['policy_kwargs','clip_range','sb3_version','observation_dim']:
 print(key,m[m.regime=='historical'][key].astype(str).unique().tolist())
p=pd.read_csv(ROOT/'results/three_route_results_126_20261027/policy_120.csv');ref=pd.read_csv(ROOT/'results/three_route_results_126_20261027/reference_annual_50.csv');ref['PFP_N']=ref.grain_yield_kg_ha/ref.total_n_kg_ha.replace(0,np.nan)
ref.groupby('site').agg({'scenario':'first','grain_yield_kg_ha':'mean','total_irrigation_mm':'mean','total_n_kg_ha':'mean','PFP_N':'mean'}).to_csv(OUT/'baseline_reference_means.csv')
summary=[]
for site in ['SY','HL','LC','YC','FQ']:
 q=p[(p.site==site)&(p.regime=='historical')].copy();rr=ref[ref.site==site];best=q.sort_values('grain_yield_kg_ha',ascending=False).iloc[0];means=rr[['grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha','PFP_N']].mean()
 d=dict(site=site,reference=rr.scenario.iloc[0],mean_yield=q.grain_yield_kg_ha.mean(),reference_yield=means.grain_yield_kg_ha,mean_yield_delta=q.grain_yield_kg_ha.mean()-means.grain_yield_kg_ha,irrigation_delta=q.total_irrigation_mm.mean()-means.total_irrigation_mm,n_delta=q.total_n_kg_ha.mean()-means.total_n_kg_ha,PFP_N_delta=q.PFP_N.mean()-means.PFP_N,PFP_N_n=q.PFP_N.count(),WP_ET=q.WP_ET_kg_m3.mean(),yield_seed_sd=q.grain_yield_kg_ha.std(ddof=1),yield_min=q.grain_yield_kg_ha.min(),yield_max=q.grain_yield_kg_ha.max(),best_seed=int(best.seed),mean_without_best=q[q.seed!=best.seed].grain_yield_kg_ha.mean(),seeds_yield_above_baseline=int((q.grain_yield_kg_ha>means.grain_yield_kg_ha).sum()))
 for key in ['gain','saving','N1','N2','N3','fixed_full_sequence']:d[key]=int(q[key].sum())
 summary.append(d)
s=pd.DataFrame(summary);s.to_csv(OUT/'historical_baseline_evidence_5.csv',index=False)
p[p.regime=='historical'].to_csv(OUT/'historical_all_seed40.csv',index=False)
print(s.round(2).to_string(index=False))
