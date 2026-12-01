from pathlib import Path
import pandas as pd
import json, subprocess, re, sys
R=Path(__file__).resolve().parents[1]
P=R/'results/five_site_selected_policy_comparison/dqn_forecast_101';P.mkdir(exist_ok=True)
chosen=pd.read_csv(R/'results/dqn_2023_case_selection_20261126/proposed_selected.csv')
models=pd.read_csv(R/'results/dqn_best_intermediate_5site_8seed_20261125/selected_checkpoints.csv')
final=pd.read_csv(R/'experiments/five_site_masked_dqn_8seed_20261125/final_checkpoint_manifest.csv')
refs=[]
for r in chosen.itertuples():
 dest=P/r.site;dest.mkdir(exist_ok=True)
 d=pd.read_csv(R/r.source/'tables'/f'{r.site}_2023_five_scenario_daily.csv',keep_default_na=False);d=d[d.scenario.eq('rl_candidate')];d.to_csv(dest/'daily.csv',index=False)
 if r.checkpoint<100000:model=models[(models.site==r.site)&(models.seed==r.seed)].iloc[0].model_path
 else:
  run=R/'experiments/five_site_masked_dqn_8seed_20261125/runs'/r.site/str(r.seed)
  latest=json.loads((run/'latest.json').read_text());model=str((run/latest['folder']/'checkpoint.zip').relative_to(R))
 (dest/'season.json').write_text(json.dumps(dict(model=model,yield_kg_ha=r.yield_kg_ha)))
 refs.append(dict(site=r.site,method='DQN',seed=r.seed,step=r.checkpoint,source=str((dest/'daily.csv').relative_to(R))))
pd.DataFrame(refs).to_csv(P/'checkpoint_sources_and_events.csv',index=False)
for r in refs:
 for arm in ['control','skip']:
  run=R/'five_site_masked_r3_forecast/runs_local_dqn_101/DQN'/r['site']/'smoke'/arm
  if (run/'replay.ok').exists():continue
  cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-w','/workspaces/gym-dssat-pdi','nifty_taussig','/opt/gym_dssat_pdi/bin/python','five_site_masked_r3_forecast/local_dqn_rain_101.py',arm,r['site'],'DQN','2023']
  print('RUN',r['site'],arm,flush=True)
  with (P/f"{r['site']}_{arm}.log").open('w') as log:subprocess.run(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT,check=True)
 code=(R/'forecast_desk/plot_rain_gate_097.py').read_text(encoding='utf-8-sig').replace('case_year_panels_seven_scenarios_2023_yc_sac_final','dqn_forecast_101').replace('runs_local_097cb','runs_local_dqn_101').replace("f'097_{site}_{method}_2023'","f'101_{site}_{method}_2023'")
 sys.argv=['plot',r['site'],'DQN'];exec(compile(code,'plot_dqn','exec'),{'__name__':'__main__'})
print('ALL REPLAYS DONE',flush=True)
