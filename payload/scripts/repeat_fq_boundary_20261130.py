from datetime import date
from original_rolling_multisite_engine_20261130 import MultiNative,O,R,get,put
root=O/'cases/FQ/DQN/2023';days=[get(p) for p in sorted((root/'days').glob('*.json'))];last=days[-1];today=date.fromisoformat(last['date']);prefix={x['date']:x['committed']['applied'] for x in days[:-1]};e=MultiNative('FQ','DQN',2023,O/'diagnostics/FQ_repeat_boundary');e.start=date.fromisoformat(days[0]['date']);w=(R/last['weather']['path']).parents[1];v=e.rollout('repeat_previous',w,prefix,today,days=1,first=last['committed']['applied']//4*15)
out={side:{k:v['first_step'][side][k]-last['committed'][side][k] for k in v['first_step'][side]} for side in ['before','after']};put(e.out/'delta.json',out);print(out,flush=True)
