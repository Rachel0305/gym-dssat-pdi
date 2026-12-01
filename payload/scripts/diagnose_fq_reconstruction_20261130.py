from datetime import date,timedelta
from original_rolling_multisite_engine_20261130 import MultiNative,O,R,get,put
root=O/'cases/FQ/DQN/2023';files=sorted((root/'days').glob('*.json'));daily=[get(p) for p in files];last=daily[-1];today=date.fromisoformat(last['date'])+timedelta(days=1);prefix={v['date']:v['committed']['applied'] for v in daily}
e=MultiNative('FQ','DQN',2023,O/'diagnostics/FQ_reconstruction');e.start=date.fromisoformat(daily[0]['date']);w,wm=e.forecast(today,7);out=[]
for name,path in [('forecast',w),('actual',e.actual_root)]:
 v=e.rollout('check_'+name,path,prefix,today,days=1);before=v['first_step']['before'];expected=last['committed']['after'];out.append(dict(kind=name,date=str(today),before=before,expected=expected,delta={k:before[k]-expected[k] for k in before}));print(out[-1],flush=True)
put(e.out/'state_comparison.json',out)
