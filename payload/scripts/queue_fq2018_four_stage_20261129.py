from pathlib import Path
import subprocess,json,time
import pandas as pd
R=Path(__file__).resolve().parents[1];B=R/'results/all_models_best_checkpoint_three_sets_20261129';O=B/'revision_fq2018_layout_stability';O.mkdir(exist_ok=True)
q=pd.read_csv(B/'four_stage_candidates.csv',keep_default_na=False);todo=q[q.site=='FQ']
for idx,r in todo.iterrows():
 p=B/'replays'/r.policy_id/'2018/season.json'
 if p.exists():continue
 (O/'fq2018_progress.json').write_text(json.dumps(dict(status='running',policy_id=r.policy_id,total=len(todo),complete=sum((B/'replays'/v/'2018/season.json').exists() for v in todo.policy_id)),indent=2))
 cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-w','/workspaces/gym-dssat-pdi','nifty_taussig','/opt/gym_dssat_pdi/bin/python','scripts/replay_fq2018_four_stage_corrected_20261129.py',str(idx),'2018']
 with (O/'fq2018_replay.log').open('a',encoding='utf-8') as f:subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
print('FQ2018 COMPLETE',len(todo),flush=True)
(O/'fq2018_progress.json').write_text(json.dumps(dict(status='complete',total=len(todo)),indent=2))
