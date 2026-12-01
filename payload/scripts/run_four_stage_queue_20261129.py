from pathlib import Path
import json,subprocess,time,sys,traceback
import pandas as pd
R=Path(__file__).resolve().parents[1];B=R/'results/all_models_best_checkpoint_three_sets_20261129'
def write(name,obj):(B/name).write_text(json.dumps(obj,indent=2),encoding='utf-8')
q=pd.read_csv(B/'four_stage_candidates.csv',keep_default_na=False)
def invoke(idx,years=None):
 row=q.iloc[idx];dest=B/'replays'/row.policy_id;dest.mkdir(parents=True,exist_ok=True)
 with (dest/'worker.log').open('a',encoding='utf-8') as f:
  cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-w','/workspaces/gym-dssat-pdi','nifty_taussig','/opt/gym_dssat_pdi/bin/python','scripts/replay_four_stage_worker_20261129.py',str(idx),*[str(y) for y in (years or [])]]
  subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
def completed(row):
 years=[y for y in range(2014,2024) if not(row.site=='FQ' and y==2018)]
 return all((B/'replays'/row.policy_id/str(y)/'season.json').exists() for y in years)
try:
 if not (B/'smoke_gate.json').exists():
  tests=[]
  for m in ['DQN','R3','A2C','PPO']:
   for stage in ['final','50k']:
    idx=q[(q.method==m)&(q.site=='HL')&(q.stage==stage)].index[0];invoke(idx,[2023]);r=q.iloc[idx]
    season=json.loads((B/'replays'/r.policy_id/'2023/season.json').read_text());assert season['ETCP_mm']>0
    tests.append(dict(method=m,stage=stage,policy_id=r.policy_id,yield_kg_ha=season['yield_kg_ha']))
  write('smoke_gate.json',dict(status='PASS',tests=tests))
  print('SMOKE PASS',flush=True)
 if '--smoke-only' in sys.argv:sys.exit(0)
 for idx,row in q.iterrows():
  if completed(row):continue
  # Release models and simulator processes after each policy; at most one active worker.
  write('progress.json',dict(status='running',policy_id=row.policy_id,index=int(idx),total=len(q),updated=time.strftime('%Y-%m-%d %H:%M:%S')))
  invoke(idx)
  assert completed(row)
  print('COMPLETE',idx+1,'/',len(q),row.policy_id,flush=True)
 write('progress.json',dict(status='replay_complete',total=len(q)))
except Exception:
 write('failure.json',dict(error=traceback.format_exc(),time=time.strftime('%Y-%m-%d %H:%M:%S')));raise
