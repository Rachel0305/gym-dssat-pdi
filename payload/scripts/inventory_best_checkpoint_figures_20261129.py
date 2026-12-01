from pathlib import Path
import json,zipfile
import pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'results/all_models_best_checkpoint_three_sets_20261129';O.mkdir(exist_ok=True)
rows=[]
def tail(path):
 if not path.exists():return {}
 with path.open('rb') as f:
  f.seek(0,2);size=f.tell();f.seek(max(0,size-16000));lines=f.read().splitlines()
 for line in reversed(lines):
  try:return json.loads(line)
  except Exception:pass
 return {}
for method in ['R3','A2C','DQN']:
 for site in ['FQ','HL','LC','SY','YC']:
  seeds=list(range(11)) if method!='A2C' else [*range(8),9,10,11]
  for seed in seeds:
   if method=='R3':base=('five_site_masked_r3' if seed<8 else 'five_site_masked_r3_add3_20261126')+'/runs/r3'
   elif method=='A2C':base=('five_site_masked_a2c_8seed' if seed<8 else 'five_site_masked_a2c_add3_20261127')+'/runs'
   else:base=('hl_masked_dqn_3seed_20261124' if site=='HL' and seed<3 else ('five_site_masked_dqn_8seed_20261125' if seed<8 else 'five_site_masked_dqn_add3_20261126'))+'/runs'
   for p in (R/'experiments'/base/site/str(seed)).glob('*/checkpoint.zip'):
    step=None
    with zipfile.ZipFile(p) as z:
     if 'data' in z.namelist():step=int(json.loads(z.read('data'))['num_timesteps'])
    if step is None:
     for name in ['updates.jsonl','dqn_updates.jsonl']:
      v=tail(p.parent/name);step=v.get('step',v.get('num_timesteps'))
      if step is not None:break
    vp=p.parent/'validation.csv';years=[]
    if vp.exists():
     d=pd.read_csv(vp);d=d[d.run_status.eq('ok')];years=sorted(d.year.unique().astype(int).tolist())
     if len(d):step=int(d.checkpoint_step.iloc[0])
    rows.append(dict(method=method,site=site,regime='',seed=seed,step=step,model=p.relative_to(R).as_posix(),evaluated_years=json.dumps(years),full_ten_years=set(years)==set(range(2014,2024))))
registry=pd.read_csv(R/'results/all_seed_diagnosis_075_20261029_attempt02/historical_augmented_model_identity_80.csv')
for x in registry.itertuples():
 p=R/x.matched_path.replace('\\','/');models=list(p.parent.glob('*.zip'))
 for m in models:
  try:
   with zipfile.ZipFile(m) as z:step=int(json.loads(z.read('data'))['num_timesteps'])
  except Exception:continue
  rows.append(dict(method='PPO',site=x.site,regime=x.regime,seed=x.seed,step=step,model=m.relative_to(R).as_posix(),evaluated_years='[]',full_ten_years=False))
d=pd.DataFrame(rows).drop_duplicates(['method','site','regime','seed','step','model']);d.to_csv(O/'checkpoint_inventory.csv',index=False)
s=d.groupby('method').agg(checkpoints=('model','size'),full_ten_year_validation=('full_ten_years','sum'),unknown_steps=('step',lambda x:x.isna().sum())).reset_index();s.to_csv(O/'inventory_summary.csv',index=False)
print(s.to_string(index=False));print(d.groupby(['method','site']).size().to_string())
