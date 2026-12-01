"""Execute the actual102 watch function against a paused subprocess."""
from pathlib import Path
import ast,json,os,signal,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from forecast_active_clock_101 import ActiveClock
OUT=ROOT/'results/pause_supervisors_102_tests_20261023';OUT.mkdir(exist_ok=False)
fake=OUT/'fake_worker.py'
fake.write_text("""from pathlib import Path
import json,time,os
p=Path(__file__).parent/'pause_train.json'
t=time.monotonic()
p.write_text(json.dumps(dict(paused=True,paused_seconds=0,pause_started_monotonic=t)))
time.sleep(2.5)
q=p.with_suffix('.tmp');q.write_text(json.dumps(dict(paused=False,paused_seconds=time.monotonic()-t,pause_started_monotonic=None)));os.replace(q,p)
time.sleep(.1)
""")
runner=ast.parse((ROOT/'scripts/run_four_site_forecast_102.py').read_text())
node=next(n for n in runner.body if isinstance(n,ast.FunctionDef) and n.name=='watch')
saved=[]
ns=dict(__file__=str(fake),OUT=OUT,sys=sys,Path=Path,subprocess=subprocess,time=time,os=os,signal=signal,STARTED=time.monotonic(),ActiveClock=ActiveClock,RUN_CLOCK=ActiveClock(OUT),directory_bytes=lambda p:0,dump=lambda name,value:saved.append((name,value)))
exec(compile(ast.Module(body=[node],type_ignores=[]),'actual_watch102','exec'),ns)
start=time.monotonic();ns['watch']('train',128,1.5);wall=time.monotonic()-start
assert wall>2.5,'Pause not exercised'
assert ns['RUN_CLOCK'].elapsed()<1.5,'Global active clock counted pause'
# Actual manager resources() must not call the old destructive host-memory gate.
manager=ast.parse((ROOT/'scripts/manage_four_site_forecast_102.py').read_text())
node=next(n for n in manager.body if isinstance(n,ast.FunctionDef) and n.name=='resources')
def forbidden():raise AssertionError('Host pressure must not kill running child')
ns=dict(OUT=OUT,START=time.monotonic(),time=time,total_paused=lambda *a,**kw:0,host_memory=forbidden)
exec(compile(ast.Module(body=[node],type_ignores=[]),'actual_resources102','exec'),ns);ns['resources']()
main=next(n for n in manager.body if isinstance(n,ast.FunctionDef) and n.name=='main')
assert 'OPEN_VERIFIED' in ast.unparse(main),'Missing closed production gate'
result=dict(status='passed',actual_inner_watch_pause_survives_short_deadline=True,global_active_clock_excludes_pause=True,actual_outer_resources_no_host_kill=True,production_gate_closed=True,wall_seconds=wall,formal_training_launched=False)
(OUT/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
