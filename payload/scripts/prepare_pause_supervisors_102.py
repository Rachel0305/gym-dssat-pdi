"""Build new production copies; never starts formal work."""
from pathlib import Path
import ast,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
def read(p):return (ROOT/p).read_text(encoding='utf-8')
def write(p,s):
    p=ROOT/p;assert not p.exists();ast.parse(s);p.write_text(s,encoding='utf-8')
runner=read('scripts/run_four_site_forecast_098.py').replace('four_site_forecast_098','four_site_forecast_102')
runner=runner.replace('from sy_forecast_disk_guard_095 import directory_bytes','from sy_forecast_disk_guard_095 import directory_bytes\nfrom forecast_active_clock_101 import ActiveClock')
runner=runner.replace('STARTED=time.monotonic()','STARTED=time.monotonic()')
runner=runner.replace('    samples=[];start=time.monotonic()',"    samples=[];start=time.monotonic();clock=ActiveClock(OUT);whole_clock=ActiveClock(OUT)\n    prior_active=time.monotonic()-STARTED")
runner=runner.replace('elapsed=time.monotonic()-start;samples.append','elapsed=clock.elapsed();samples.append')
runner=runner.replace('if time.monotonic()-STARTED>8*3600:', 'if prior_active+whole_clock.elapsed()>8*3600:')
runner=runner.replace("    tmp=OUT/f'temp_{stage}';tmp.mkdir();tempfile.tempdir=str(tmp)","    tmp=OUT/f'temp_{stage}';tmp.mkdir();tempfile.tempdir=str(tmp)\n    from forecast_memory_pause_099 import MemoryPause\n    pauser=MemoryPause(BATCH/'host_memory.json',OUT/f'pause_{stage}.json')\n    pauser.write(False)\n    pauser.checkpoint()\n    def flush_training():\n        try:training_log.flush()\n        except (NameError,UnboundLocalError):pass")
runner=runner.replace('    def check_observation(env,obs):','    def check_observation(env,obs):\n        pauser.checkpoint(flush_training)')
runner=runner.replace('    counter=[0]', '    from forecast_recovery_101 import save_bundle\n    counter=[0]')
runner=runner.replace('            return super().reset(*args,**kwargs)', '            self.replay_actions=[]\n            return super().reset(*args,**kwargs)')
runner=runner.replace('            requested=int(np.asarray(action).item());assert mask[requested]','            requested=int(np.asarray(action).item());assert mask[requested]\n            self.replay_actions.append(requested)')
runner=runner.replace('        def _on_step(self):',"        def _on_rollout_start(self):\n            pauser.checkpoint(flush_training)\n            if self.model.num_timesteps>0 and self.model.num_timesteps%1008==0:\n                training_log.flush()\n                save_bundle(OUT/f'recovery_{self.model.num_timesteps}',self.model,env)\n        def _on_step(self):")
manager=read('scripts/manage_four_site_forecast_098.py').replace('four_site_forecast_098','four_site_forecast_102')
manager=manager.replace('from sy_forecast_disk_guard_095 import directory_bytes','from sy_forecast_disk_guard_095 import directory_bytes\nfrom forecast_active_clock_101 import ActiveClock,total_paused')
manager=manager.replace("    assert 0<=time.time()-value['updated_unix']<=120,'Host memory telemetry missing/stale'\n    return value['available_bytes']","    return value['available_bytes'] if 0<=time.time()-value['updated_unix']<=120 else 0")
manager=manager.replace("    assert host_memory()>=512*1024**2,'Windows host available RAM below512MiB'",'    # Host pressure is handled cooperatively by the worker, never by killing it.')
manager=manager.replace("assert time.monotonic()-START<72*3600", "assert time.monotonic()-START-total_paused(OUT,queue=True)<72*3600")
manager=manager.replace('    while host_memory()<1536*1024**2:', '    healthy_since=None\n    while True:\n        if host_memory()>=3072*1024**2:\n            if healthy_since is None:healthy_since=time.monotonic()\n            if time.monotonic()-healthy_since>=300:break\n        else:healthy_since=None')
manager=manager.replace('required_host_mib=1536','required_host_mib=3072')
manager=manager.replace('    start=time.monotonic();samples=[]','    start=time.monotonic();samples=[];clock=ActiveClock(folder)')
manager=manager.replace('elapsed=time.monotonic()-start','elapsed=clock.elapsed()')
monitor=read('scripts/monitor_forecast_host_memory_098.py').replace('four_site_forecast_098_20261023','four_site_forecast_102_20261023')
files={'scripts/run_four_site_forecast_102.py':runner,'scripts/manage_four_site_forecast_102.py':manager,'scripts/monitor_forecast_host_memory_102.py':monitor}
for p,s in files.items():write(p,s)
plan=json.loads(read('configs/four_site_forecast_098.json'));plan['output_root']='results/four_site_forecast_102_20261023'
plan['production_gate']='CLOSED: real recovery and supervisor fault tests required; no formal process launched by preparation'
for p in [*files,'src/forecast_memory_pause_099.py','src/forecast_recovery_101.py','src/forecast_active_clock_101.py']:
    plan['frozen_sha256'][p]=hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
p=ROOT/'configs/four_site_forecast_102.json';assert not p.exists();p.write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
print('102 prepared, production gate CLOSED')
