"""Read-only installed-package inspection led to this project-local reset test."""
from datetime import date,timedelta
from original_rolling_multisite_engine_20261130 import MultiNative,O,R,get,put
root=O/'cases/FQ/DQN/2023';daily=[get(p) for p in sorted((root/'days').glob('*.json'))];last=daily[-1];nextday=date.fromisoformat(last['date'])+timedelta(days=1);past={x['date']:x['committed']['applied'] for x in daily}
e=MultiNative('FQ','DQN',2023,O/'diagnostics/FQ_cold_reset');e.start=date.fromisoformat(daily[0]['date']);factory=e.batch.base.make_env
def cold_factory(*args,**kwargs):
 env=factory(*args,**kwargs);env.unwrapped.close();return env
e.batch.base.make_env=cold_factory
previous=(R/last['weather']['path']).parents[1];current,_=e.forecast(nextday,7);out=[]
for name,path in [('previous_forecast',previous),('current_forecast',current),('actual',e.actual_root)]:
 v=e.rollout(name,path,past,nextday,days=1);records=get(R/v['records_path']);out.append(dict(kind=name,current_before=v['first_step']['before'],last_after=next(x['after'] for x in records if x['date']==last['date']),records_path=v['records_path']));print(out[-1],flush=True)
actual=out[-1];deltas=[dict(kind=x['kind'],max_state_delta=max(abs(x['last_after'][k]-actual['last_after'][k]) for k in actual['last_after']),delta={k:x['last_after'][k]-actual['last_after'][k] for k in actual['last_after']}) for x in out];put(e.out/'comparisons.json',dict(states=out,deltas=deltas));print('COLD COMPARISONS',deltas,flush=True)
