from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from run_yc_additional_seeds_8_15_20261101 import pilot,OUT
from yc_rollout_recovery_20261101 import install,resume
m=pilot();test=OUT/'recovery_smoke_validation';m.TASK_ROOT=test;m.TRAIN_ROOT=test/'training';m.EVAL_ROOT=test/'evaluation';m.EVAL_RUN_ROOT=m.EVAL_ROOT;m.TOTAL_TIMESTEPS=432;m.CHECKPOINT_STEPS=[432]
run=m.TRAIN_ROOT/'historical/ppo_seed_9';install(m,run)
r=m.train_model('HISTORICAL_WEATHER',9)
assert r['run_status']=='completed',r
# Use a new pilot module and fresh simulator process, as after an interruption.
n=pilot();n.TASK_ROOT=test;n.TRAIN_ROOT=test/'training';n.TOTAL_TIMESTEPS=432;n.CHECKPOINT_STEPS=[432]
result=resume(n,run,9,verify_only=True)
(test/'recovery_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result))
