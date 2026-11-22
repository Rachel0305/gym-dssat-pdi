import csv, hashlib, json, shutil
from pathlib import Path
d=Path('forecast_desk')
out=d/'058_paper_forecast_freeze_20261122'
out.mkdir(exist_ok=True)
paper=Path('results/five_site_selected_policy_comparison')
plots=d/'053_all_four_checkpoints_2023'
manifest=[]
def read(path):
 with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def copy(src,dst):
 src=Path(src)
 assert src.resolve().is_relative_to(Path.cwd())
 target=out/dst

 target.parent.mkdir(parents=True,exist_ok=True)
 if not target.exists():shutil.copy2(src,target)
 assert hashlib.file_digest(open(src,"rb"),"sha256").hexdigest()==hashlib.file_digest(open(target,"rb"),"sha256").hexdigest(),target
 manifest.append(dict(source=str(src.relative_to(Path.cwd()) if src.is_absolute() else src).replace('\\','/'),file=dst,bytes=target.stat().st_size,sha256=hashlib.file_digest(open(target,'rb'),'sha256').hexdigest()))
def write(name,rows):
 with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
screen=d/'056_screen_all_2023/screen_all_80.csv'
rows=read(screen)
chosen=[r for r in rows if r['strict']==r['no_extra_inputs']=='True']
assert {(r['algorithm'],r['site'],r['step']) for r in chosen}=={('PPO','SY','50112'),('A2C','YC','25056'),('A2C','YC','50112'),('A2C','YC','100080')}
for r in rows:
 a,s,step=(r[k] for k in ('algorithm','site','step'))
 key=f'{a}_{s}_{step}'
 src=Path('five_site_masked_r3_forecast')
 task={'R3':'016','PPO':'017'}.get(a)
 run=src/(f'runs_local_{task}_{s}/{a.lower()}/{s}/0/smoke' if task else f'runs_local_019/{a.lower()}/{s}/0')
 vals=[(p,v) for p in run.glob('*/validation.csv') for v in read(p) if v['year']=='2023' and v['checkpoint_step']==step and v['run_status']=='ok']
 (p,v),=vals
 model=p.parent/'checkpoint.zip'
 model_dir="local_models" if model.stat().st_size >= 5_000_000 else "models"
 copy(model,f'{model_dir}/forecast/{key}.zip')
 copy(p,f'validation/forecast/{key}.csv')
 copy(Path(v['daily_csv_path']),f'daily/forecast/{key}_2023.csv')
 copy(plots/Path(r['figure']).with_suffix('.pdf'),f'figures/forecast/{key}_2023.pdf')
 if r in chosen:
  copy(plots/r['figure'],f'figures/selected/{key}_2023.png')
  r['frozen_model']=f'models/forecast/{key}.zip'
  r['frozen_figure']=f'figures/selected/{key}_2023.png'
for pattern in ('annual_site_panels_case_overlap_yc_sac_final','case_year_panels_seven_scenarios_2023_yc_sac_final','paper_composite_case_annual_yc_sac_final'):
 for p in (paper/pattern).iterdir():
  if p.is_file():copy(p,f'paper/{pattern}/{p.name}')
refs=read(paper/'case_year_panels_seven_scenarios_2023_yc_sac_final/checkpoint_sources_and_events.csv')
missing=[]
for r in refs:
 tag=f"{r['method']}_{r['site']}_{r['seed']}_{r['step']}"
 p=Path(r['source'])
 if not p.is_file():missing.append(str(p));continue
 copy(p,f'daily/no_forecast/{tag}_2023.csv')
 meta=p.with_name('season.json')
 if meta.is_file():
  m=json.loads(meta.read_text(encoding='utf-8-sig')).get('model')
  if m:
   m=Path(m)
   if m.is_file():
    model_dir="local_models" if m.stat().st_size >= 5_000_000 else "models"
    copy(m,f'{model_dir}/no_forecast/{tag}.zip')
   else:missing.append(str(m))
  else:missing.append(f'{tag}: model path absent from season.json')
 elif r['method'] in ('PPO','R3','A2C','SAC'):missing.append(f'{tag}: no season.json')
for p in [screen,plots/'event_details_four_algorithms.csv',d/'056_screen_all_2023/experiment_record.md',d/'057_earlier_replay_screen.csv']:
 copy(p,f'evidence/{p.name}')
for name in ('forecast_rain.py','forecast_observation.py','local_long_016.py','local_ppo_017.py','local_algorithms_019.py'):
 copy(Path('five_site_masked_r3_forecast')/name,f'code/{name}')
for name in ('screen_all_056.py','screen_rain_events_051.py','PROMPT_056_screen_all_2023.md'):
 copy(d/name,f'code/{name}')
write('selected_four.csv',chosen)
write('manifest_sha256.csv',manifest)
write('github_manifest_sha256.csv',[r for r in manifest if not r['file'].startswith('local_models/')])
(out/'missing_sources.txt').write_text('\n'.join(missing)+'\n',encoding='utf-8')
print(len(manifest),sum(r['bytes'] for r in manifest),len(missing),missing)
