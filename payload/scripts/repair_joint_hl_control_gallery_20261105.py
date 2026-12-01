"""Replace outdated HL daily controls with existing corrected daily controls."""
import ast,json,hashlib,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/weather_ppo_joint_five_scenario_gallery_20261105'
target=OUT/'HL'
backup=ROOT/'backups/joint_gallery_HL_before_control_correction_20261105'
assert not backup.exists();backup.parent.mkdir(exist_ok=True);shutil.copytree(target,backup)
src=ROOT/'results/forecast_five_scenario_120_corrected_HL_20261027/HL/seed_00/tables/five_scenario_daily.csv'
old=pd.read_csv(target/'tables/HL_five_scenario_daily.csv',keep_default_na=False,na_values=[''])
controls=pd.read_csv(src,keep_default_na=False,na_values=['']);controls['scenario']=controls.scenario.replace({'dssat_auto':'dssat_auto_external_n'})
daily=pd.concat([controls[~controls.scenario.eq('rl_candidate')],old[old.scenario.eq('rl_candidate')]],ignore_index=True)
for _,idx in daily.groupby(['year','scenario']).groups.items():
    g=daily.loc[idx].sort_values('dap');daily.loc[g.index,'unified_cumulative_reward']=.158*g.grain_yield_kg_ha-1.1*g.irrigation_executed_mm.cumsum()-1.58*g.nitrogen_executed_kg_ha.cumsum()
assert daily[daily.scenario.eq('dssat_auto_external_n')].nitrogen_executed_kg_ha.sum()==0
daily.to_csv(target/'tables/HL_five_scenario_daily.csv',index=False)
daily[(daily.irrigation_executed_mm>0)|(daily.nitrogen_executed_kg_ha>0)].to_csv(target/'tables/HL_five_scenario_management_events.csv',index=False)
source=ROOT/'src/053_lca_lowIC_site_transfer/run_053_03_lca_lowIC_five_scenario_figures.py';text=source.read_text(encoding='utf-8-sig');tree=ast.parse(text)
nodes=[n for n in tree.body if (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ['SCENARIOS','COLORS','STYLES','LABELS'] for t in n.targets)) or (isinstance(n,ast.FunctionDef) and n.name=='plot_year')]
ns=dict(np=np,pd=pd,plt=plt,Path=Path);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),ns)
ns['LABELS']['rl_candidate']='PPO joint: augmentation + perfect forecast';ns['LABELS']['dssat_auto_external_n']='DSSAT native auto (N=0)'
func=ast.get_source_segment(text,next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='plot_year'))
exec(func.replace('LCA{year}','HL{year} joint seed0').replace('053_03_lca','HL_joint'),ns)
for year in range(2014,2024):ns['plot_year'](daily[daily.year.eq(year)],year,target/'figures')
manifest=json.loads((OUT/'source_sha256.json').read_text());manifest[str(src.relative_to(ROOT))]=hashlib.sha256(src.read_bytes()).hexdigest();(OUT/'source_sha256.json').write_text(json.dumps(manifest,indent=2))
audit=json.loads((target/'audit.json').read_text());audit['corrected_daily_control_source']=str(src.relative_to(ROOT));audit['native_auto_N_zero_verified']=True;(target/'audit.json').write_text(json.dumps(audit,indent=2))
print('HL corrected controls: 10 daily figures regenerated')
