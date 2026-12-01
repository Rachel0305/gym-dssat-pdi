from pathlib import Path
import pandas as pd
import subprocess,shutil,json
R=Path(__file__).resolve().parents[1];B=R/'results/top8_all_four_three_sets_20261128';B.mkdir(exist_ok=True)
old=R/'results/top8_dqn_r3_three_sets_20261127'
# Reuse completed DQN/R3 annual replay tables and daily streams; no DSSAT rerun.
for p in (old/'replays').glob('*/*/*'):
 dest=B/'replays'/p.relative_to(old/'replays');dest.mkdir(parents=True,exist_ok=True)
 for name in ['seasons.csv',*[f'{y}/daily.csv' for y in range(2014,2024)]]:
  target=dest/name;target.parent.mkdir(exist_ok=True)
  if not target.exists():shutil.copy2(p/name,target)
a=pd.read_csv(R/'results/a2c_top8_yield_aligned_20261128/selected_top8.csv').rename(columns={'checkpoint':'step','model_path':'model'})
previous=pd.read_csv(old/'selected_models.csv');pd.concat([previous,a],ignore_index=True).to_csv(B/'selected_models.csv',index=False)
# Adapt the already working replay pipeline, restoring its archived A2C cache.
code=(R/'scripts/replay_top8_dqn_r3_20261127.py').read_text(encoding='utf-8-sig')
code=code.replace('top8_dqn_r3_three_sets_20261127','top8_all_four_three_sets_20261128').replace('dqn_r3_top8_yield_aligned_20261127','a2c_top8_yield_aligned_20261128')
code=code.replace("candidates.to_csv(out/'selected_models.csv',index=False)","candidates.to_csv(out/'a2c_selected_models.csv',index=False)")
code=code.replace("code=code.replace('cache=cached(method,site,seed,step,year)','cache=None')", "code=code.replace('cache=cached(method,site,seed,step,year)', 'cache=None if site==\"FQ\" and year==2018 else cached(method,site,seed,step,year)')")
# Cached final A2C tables already exist for original seeds; only missing seasons simulate.
entry=R/'scripts/replay_a2c_top8_20261128_generated.py';entry.write_text(code,encoding='utf-8')
cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-w','/workspaces/gym-dssat-pdi','nifty_taussig','/opt/gym_dssat_pdi/bin/python',entry.relative_to(R).as_posix()]
with (B/'a2c_replay.log').open('w') as log:subprocess.run(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT,check=True)
code=(R/'scripts/build_top8_three_sets_20261127.py').read_text(encoding='utf-8-sig')
code=code.replace('top8_dqn_r3_three_sets_20261127','top8_all_four_three_sets_20261128').replace('assert len(seasons)==800','assert len(seasons)==1200')
code=code.replace("['PPO Top 8','A2C','Expert']","['PPO Top 8','Expert']").replace("refs.method.isin(['PPO','A2C'])","refs.method.isin(['PPO'])")
code=code.replace("original.policy.isin(['SAC','R3'])","original.policy.isin(['SAC','R3','A2C'])").replace("for method in ['R3','DQN']:","for method in ['R3','DQN','A2C']:")
code=code.replace('top8_rain7_20261127','all_four_top8_rain7_20261128')
# Existing seven-day evaluations can be reused only for exactly the same selected policy.
anchor="for arm in ['control','skip']:\n  if (run/arm/'replay.ok').exists():continue"
replacement="""previous_refs=pd.read_csv(root/'top8_rain7_20261127/checkpoint_sources_and_events.csv')
 match=previous_refs[(previous_refs.site==site)&(previous_refs.method==method)&(previous_refs.seed==row['seed'])&(previous_refs.step==row['step'])]
 if len(match)==1:
  previous_run=R/'five_site_masked_r3_forecast/runs_top8_rain7_20261127'/method/site/'smoke'
  if all((previous_run/arm/'replay.ok').exists() for arm in ['control','skip']):
   run=previous_run
 for arm in ['control','skip']:
  if (run/arm/'replay.ok').exists():continue"""
assert anchor in code;code=code.replace(anchor,replacement)
code=code.replace("'five_site_masked_r3_forecast/local_top8_rain7_20261127.py'","'five_site_masked_r3_forecast/local_all_four_rain7_20261128.py'")
code=code.replace("sys.argv=['plot',site,method];exec", "code=code.replace(\"run=Path('five_site_masked_r3_forecast/runs_all_four_top8_rain7_20261128')/method/site/'smoke/skip'\",'run=Path('+repr(str(run/'skip'))+')')\n sys.argv=['plot',site,method];exec")
# New independent rule runner; old five/seven-day results remain unchanged.
runner=(R/'five_site_masked_r3_forecast/local_top8_rain7_20261127.py').read_text(encoding='utf-8-sig').replace('top8_rain7_20261127','all_four_top8_rain7_20261128')
(R/'five_site_masked_r3_forecast/local_all_four_rain7_20261128.py').write_text(runner,encoding='utf-8')
(R/'five_site_masked_r3_forecast/local_all_four_top8_rain7_20261128.py').write_text(runner,encoding='utf-8')
entry=R/'scripts/build_all_four_top8_20261128_generated.py';entry.write_text(code,encoding='utf-8')
with (B/'build.log').open('w') as log:subprocess.run(['python',str(entry)],cwd=R,stdout=log,stderr=subprocess.STDOUT,check=True)
print('ALL FOUR TOP8 THREE SETS DONE',flush=True)
