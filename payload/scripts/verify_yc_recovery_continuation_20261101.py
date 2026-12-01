from pathlib import Path
import sys,json,zipfile,io
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from run_yc_additional_seeds_8_15_20261101 import pilot,OUT
from yc_rollout_recovery_20261101 import install,resume
import torch
base=OUT/'recovery_smoke_validation';run=base/'training/historical/ppo_seed_9'
m=pilot();m.TASK_ROOT=base;m.TRAIN_ROOT=base/'training';m.TOTAL_TIMESTEPS=576;m.CHECKPOINT_STEPS=[576]
result=resume(m,run,9,target_steps=576,evaluate=False)
n=pilot();ref=OUT/'recovery_uninterrupted_validation';n.TASK_ROOT=ref;n.TRAIN_ROOT=ref/'training';n.TOTAL_TIMESTEPS=576;n.CHECKPOINT_STEPS=[576]
rundir=n.TRAIN_ROOT/'historical/ppo_seed_9';install(n,rundir);r=n.train_model('HISTORICAL_WEATHER',9);assert r['run_status']=='completed'
def state(p):
 with zipfile.ZipFile(p) as z:return torch.load(io.BytesIO(z.read('policy.pth')),weights_only=True,map_location='cpu')
a=state(run/'recovery/step_000576/model.zip');b=state(rundir/'recovery/step_000576/model.zip')
error=max((a[k]-b[k]).abs().max().item() for k in a)
assert error<=1e-7,error
payload={'resumed_from':432,'continued_to':576,'compared_to_uninterrupted_steps':576,'max_policy_parameter_abs_error':error,'passed':True}
(base/'continuation_verification.json').write_text(json.dumps(payload,indent=2));print(json.dumps(payload))
